"""Hybrid Evidence Retriever (BM25 unigram+bigram + BiEncoderProtocol + RRF).

Stage 1 (CPU-only):
- Splits `context` into sentences with exact `char_span` on the original unmodified string.
- Uses a lightweight Vietnamese-aware tokenizer that preserves numbers, dates, currencies,
  and SKU/legal alphanumeric codes intact while generating syllable unigrams and bigrams.
- Combines BM25 lexical rankings with a `BiEncoderProtocol` dense retriever (defaulting to
  a fast deterministic lexical-hash encoder on CPU) via Reciprocal Rank Fusion (RRF, k=60).
- Returns Top-k `EvidenceSpan` objects conforming to `contracts/schemas.py`.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import math
import re
from typing import Protocol, Sequence, runtime_checkable
import unicodedata

from contracts.schemas import EvidenceSpan
from engine.src.claim_splitter import TextSpanSegment, split_sentences_with_spans

# Order matters: preserve legal codes, SKUs, dates, currency/decimals BEFORE plain words.
_TOKEN_RE = re.compile(
    r"\d+/\d{4}/[a-zà-ỹđ]+(?:-[a-zà-ỹđ]+)*"           # Legal doc codes: 15/2026/nđ-cp
    r"|\b[a-zà-ỹđ]*\d+[a-zà-ỹđ0-9]*(?:-[a-zà-ỹđ0-9]+)+\b"  # SKU/code starting with or containing digits: sku-12345
    r"|\b[a-zà-ỹđ]+(?:-[a-zà-ỹđ0-9]+)+\b"              # Hyphenated codes: nđ-cp, tt-btc, b2-onnx
    r"|\b\d{1,4}[/-]\d{1,2}(?:[/-]\d{2,4})?\b"         # Dates: 15/03/2026, 2026-03-15
    r"|\d+(?:[.,]\d+)*(?:%|₫|(?:vnđ|vnd|đ|tr|k)(?!\w))?"  # Numbers/currency/percentages: 1.500.000đ, 12.5%, 1.5tr
    r"|[a-zà-ỹđ]+",                                    # Vietnamese syllables
    re.IGNORECASE,
)

_SYLLABLE_ONLY_RE = re.compile(r"^[a-zà-ỹđ]+$")


def tokenize_vietnamese(text: str, *, include_bigrams: bool = True) -> list[str]:
    """Tokenize Vietnamese text into unigrams (+ optional syllable bigrams).

    Numbers, currency amounts, dates, and SKU/legal codes remain atomic tokens.
    """
    normalized = unicodedata.normalize("NFKC", text).lower()
    unigrams = _TOKEN_RE.findall(normalized)
    if not include_bigrams or len(unigrams) < 2:
        return unigrams

    tokens = list(unigrams)
    for i in range(len(unigrams) - 1):
        left, right = unigrams[i], unigrams[i + 1]
        if _SYLLABLE_ONLY_RE.match(left) and _SYLLABLE_ONLY_RE.match(right):
            tokens.append(f"{left}_{right}")
    return tokens


@runtime_checkable
class BiEncoderProtocol(Protocol):
    """Protocol for dense bi-encoder models (mock/lightweight in Stage 1, ONNX in Stage 2)."""

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        ...


class LightweightLexicalBiEncoder:
    """Fast pure-CPU hashing-projection bi-encoder for Stage 1 (zero external weights).

    Projects syllable unigrams, bigrams, and character 3-grams into a fixed-size L2-normalized
    dense vector so cosine similarity captures both exact tokens and Vietnamese morphological/typo overlap.
    """

    def __init__(self, dim: int = 256) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = dim

    def _encode_single(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = tokenize_vietnamese(text, include_bigrams=True)

        # Token features (higher weight for full unigrams/bigrams/SKUs/numbers)
        for tok in tokens:
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            val = int.from_bytes(digest, "little")
            idx = val % self.dim
            sign = 1.0 if ((val >> 8) & 1) == 0 else -1.0
            weight = 1.5 if "_" in tok else 1.0
            vec[idx] += sign * weight

        # Character 3-grams on compact normalized text for soft semantic/lexical smoothing
        compact = " ".join(tokens[:48])
        if len(compact) >= 3:
            for i in range(len(compact) - 2):
                gram = compact[i : i + 3]
                digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest()
                val = int.from_bytes(digest, "little")
                idx = val % self.dim
                sign = 1.0 if ((val >> 8) & 1) == 0 else -1.0
                vec[idx] += sign * 0.25

        norm = math.sqrt(sum(x * x for x in vec))
        if norm > 0.0:
            inv = 1.0 / norm
            return [x * inv for x in vec]
        return vec

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._encode_single(t) for t in texts]


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return max(0.0, min(1.0, dot))


class LightweightBM25:
    """Pure-CPU Okapi BM25+ index supporting Vietnamese unigrams and bigrams."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._doc_term_freqs: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        self._avgdl: float = 0.0
        self._idf: dict[str, float] = {}
        self._num_docs: int = 0

    def fit(self, documents: Sequence[str]) -> None:
        self._doc_term_freqs = []
        self._doc_lens = []
        df: Counter[str] = Counter()

        for doc in documents:
            tokens = tokenize_vietnamese(doc, include_bigrams=True)
            tf = Counter(tokens)
            self._doc_term_freqs.append(tf)
            self._doc_lens.append(len(tokens))
            for term in tf:
                df[term] += 1

        self._num_docs = len(documents)
        self._avgdl = (sum(self._doc_lens) / self._num_docs) if self._num_docs > 0 else 0.0
        # Smoothed positive IDF (safe even when N=1 or df=N)
        self._idf = {
            term: math.log(1.0 + (self._num_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def score_all(self, query: str) -> list[float]:
        if self._num_docs == 0:
            return []
        query_tokens = tokenize_vietnamese(query, include_bigrams=True)
        if not query_tokens:
            return [0.0] * self._num_docs

        avgdl = self._avgdl if self._avgdl > 0.0 else 1.0
        scores = [0.0] * self._num_docs

        for q_term in query_tokens:
            idf = self._idf.get(q_term)
            if idf is None:
                continue
            for doc_idx, tf_map in enumerate(self._doc_term_freqs):
                tf = tf_map.get(q_term, 0)
                if tf == 0:
                    continue
                dl = self._doc_lens[doc_idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / avgdl))
                scores[doc_idx] += idf * ((tf * (self.k1 + 1.0)) / denom)

        return scores


class HybridRetriever:
    """Hybrid BM25 + BiEncoder retriever fused with Reciprocal Rank Fusion (RRF, k=60)."""

    def __init__(
        self,
        *,
        bi_encoder: BiEncoderProtocol | None = None,
        rrf_k: int = 60,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
    ) -> None:
        self.bi_encoder: BiEncoderProtocol = bi_encoder or LightweightLexicalBiEncoder()
        self.rrf_k = rrf_k
        self._bm25 = LightweightBM25(k1=bm25_k1, b=bm25_b)
        self._segments: list[TextSpanSegment] = []
        self._doc_embeddings: list[list[float]] = []

    @property
    def segments(self) -> list[TextSpanSegment]:
        return list(self._segments)

    def index(self, context: str) -> list[TextSpanSegment]:
        """Split `context` into sentences with exact `char_span` and build hybrid indices."""
        self._segments = split_sentences_with_spans(context, split_on_semicolon=False)
        texts = [seg.text for seg in self._segments]
        self._bm25.fit(texts)
        self._doc_embeddings = self.bi_encoder.encode(texts) if texts else []
        return list(self._segments)

    def retrieve(self, query: str, *, top_k: int = 3) -> list[EvidenceSpan]:
        """Retrieve Top-`top_k` `EvidenceSpan`s for `query` using RRF (k=60)."""
        n = len(self._segments)
        if n == 0 or top_k <= 0:
            return []

        bm25_scores = self._bm25.score_all(query)
        query_emb = self.bi_encoder.encode([query])[0]
        dense_scores = [_cosine_similarity(query_emb, doc_emb) for doc_emb in self._doc_embeddings]

        # 1-indexed rankings (deterministic tie-break by sentence index)
        bm25_order = sorted(range(n), key=lambda idx: (-bm25_scores[idx], idx))
        dense_order = sorted(range(n), key=lambda idx: (-dense_scores[idx], idx))

        bm25_ranks = {doc_idx: rank + 1 for rank, doc_idx in enumerate(bm25_order)}
        dense_ranks = {doc_idx: rank + 1 for rank, doc_idx in enumerate(dense_order)}

        max_possible_rrf = 2.0 / (self.rrf_k + 1.0)
        fused: list[tuple[float, float, int]] = []

        for doc_idx in range(n):
            rrf_raw = (1.0 / (self.rrf_k + bm25_ranks[doc_idx])) + (
                1.0 / (self.rrf_k + dense_ranks[doc_idx])
            )
            if bm25_scores[doc_idx] <= 0.0 and dense_scores[doc_idx] <= 0.0:
                norm_score = 0.0
            else:
                norm_score = min(1.0, max(0.0, rrf_raw / max_possible_rrf))
            # Sort by RRF descending, then raw BM25+dense tie-break, then sentence index
            tie_break = bm25_scores[doc_idx] + dense_scores[doc_idx]
            fused.append((rrf_raw, tie_break, doc_idx))

        fused.sort(key=lambda item: (-item[0], -item[1], item[2]))

        results: list[EvidenceSpan] = []
        for rrf_raw, _, doc_idx in fused[:top_k]:
            seg = self._segments[doc_idx]
            if bm25_scores[doc_idx] <= 0.0 and dense_scores[doc_idx] <= 0.0:
                retrieval_score = 0.0
            else:
                retrieval_score = round(min(1.0, max(0.0, rrf_raw / max_possible_rrf)), 6)
            results.append(
                EvidenceSpan(
                    sentence_index=seg.index,
                    text=seg.text,
                    char_span=seg.char_span,
                    retrieval_score=retrieval_score,
                )
            )
        return results

    def retrieve_from_context(
        self,
        context: str,
        query: str,
        *,
        top_k: int = 3,
    ) -> list[EvidenceSpan]:
        """Convenience one-shot index + retrieve."""
        self.index(context)
        return self.retrieve(query, top_k=top_k)
