"""Semantic, lexical, and length-ratio similarity features for Evidence-Aware B2."""
from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from typing import Any

import numpy as np

from engine.src.claim_splitter import split_sentences_with_spans

_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)


def _tokenize_words(text: str) -> list[str]:
    norm = unicodedata.normalize("NFKC", text or "").lower()
    return _WORD_RE.findall(norm)


def _char_ngrams(text: str, n: int = 3) -> Counter[str]:
    norm = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text or "").lower()).strip()
    if len(norm) < n:
        return Counter([norm]) if norm else Counter()
    return Counter(norm[i : i + n] for i in range(len(norm) - n + 1))


def _cosine_counter(a: Counter[str], b: Counter[str]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(v * b[k] for k, v in a.items() if k in b)
    if dot <= 0:
        return 0.0
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return float(dot / max(1e-9, na * nb))


def _bigrams(tokens: list[str]) -> set[tuple[str, str]]:
    if len(tokens) < 2:
        return set()
    return {(tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1)}


def extract_similarity_features(
    context: str,
    prompt: str,
    response: str,
    *,
    dense_sim: float | None = None,
) -> dict[str, float]:
    """Compute CPU-fast lexical, char-ngram, sentence-level similarity & length stats."""
    ctx_toks = _tokenize_words(context)
    prm_toks = _tokenize_words(prompt)
    rsp_toks = _tokenize_words(response)

    ctx_set = set(ctx_toks)
    rsp_set = set(rsp_toks)
    ctx_cnt = Counter(ctx_toks)
    prm_cnt = Counter(prm_toks)
    rsp_cnt = Counter(rsp_toks)

    word_cos_ctx_rsp = _cosine_counter(ctx_cnt, rsp_cnt)
    word_cos_prm_rsp = _cosine_counter(prm_cnt, rsp_cnt)
    char3_cos_ctx_rsp = _cosine_counter(_char_ngrams(context, 3), _char_ngrams(response, 3))

    novel_tokens = rsp_set - ctx_set - set(prm_toks)
    novel_token_ratio = len(novel_tokens) / max(1, len(rsp_set))
    unigram_coverage = len(rsp_set & ctx_set) / max(1, len(rsp_set))

    rsp_bi = _bigrams(rsp_toks)
    ctx_bi = _bigrams(ctx_toks)
    bigram_overlap = len(rsp_bi & ctx_bi) / max(1, len(rsp_bi))

    # Sentence-level alignment against context sentences
    ctx_sents = split_sentences_with_spans(context, split_on_semicolon=False)
    if not ctx_sents:
        sent_sims = [0.0]
    else:
        rsp_c3 = _char_ngrams(response, 3)
        sent_sims = []
        for sent in ctx_sents:
            s_toks = Counter(_tokenize_words(sent.text))
            s_c3 = _char_ngrams(sent.text, 3)
            sim = 0.55 * _cosine_counter(s_toks, rsp_cnt) + 0.45 * _cosine_counter(s_c3, rsp_c3)
            sent_sims.append(sim)

    sent_sims_sorted = sorted(sent_sims, reverse=True)
    max_sent_sim = sent_sims_sorted[0]
    mean_top2_sent_sim = float(np.mean(sent_sims_sorted[:2]))
    min_sent_sim = sent_sims_sorted[-1]

    semantic_sim = (
        float(dense_sim)
        if dense_sim is not None
        else float(0.45 * word_cos_ctx_rsp + 0.30 * char3_cos_ctx_rsp + 0.25 * max_sent_sim)
    )

    return {
        "semantic_similarity": round(semantic_sim, 4),
        "word_cos_ctx_rsp": round(word_cos_ctx_rsp, 4),
        "word_cos_prm_rsp": round(word_cos_prm_rsp, 4),
        "char3_cos_ctx_rsp": round(char3_cos_ctx_rsp, 4),
        "unigram_coverage": round(unigram_coverage, 4),
        "bigram_overlap": round(bigram_overlap, 4),
        "novel_token_ratio": round(novel_token_ratio, 4),
        "max_sent_sim": round(max_sent_sim, 4),
        "mean_top2_sent_sim": round(mean_top2_sent_sim, 4),
        "min_sent_sim": round(min_sent_sim, 4),
        "ctx_len_words": float(len(ctx_toks)),
        "prm_len_words": float(len(prm_toks)),
        "rsp_len_words": float(len(rsp_toks)),
        "rsp_to_ctx_ratio": round(len(rsp_toks) / max(1, len(ctx_toks)), 4),
    }


class SimilarityFeatureExtractor:
    """Batch extractor supporting optional SentenceTransformer dense embeddings on GPU."""

    def __init__(self, dense_model_name: str | None = None, device: str = "cpu") -> None:
        self.dense_model_name = dense_model_name
        self.device = device
        self._dense_encoder: Any = None

    def _ensure_dense(self) -> Any:
        if self._dense_encoder is None and self.dense_model_name:
            from sentence_transformers import SentenceTransformer

            self._dense_encoder = SentenceTransformer(self.dense_model_name, device=self.device)
        return self._dense_encoder

    def extract_batch(
        self,
        contexts: list[str],
        prompts: list[str],
        responses: list[str],
    ) -> list[dict[str, float]]:
        dense_sims: list[float | None] = [None] * len(contexts)
        if self.dense_model_name:
            enc = self._ensure_dense()
            ctx_emb = enc.encode(contexts, normalize_embeddings=True, batch_size=32, show_progress_bar=False)
            rsp_emb = enc.encode(responses, normalize_embeddings=True, batch_size=32, show_progress_bar=False)
            dots = np.sum(ctx_emb * rsp_emb, axis=1)
            dense_sims = [float(max(0.0, min(1.0, (d + 1.0) / 2.0))) for d in dots]

        return [
            extract_similarity_features(c, p, r, dense_sim=ds)
            for c, p, r, ds in zip(contexts, prompts, responses, dense_sims)
        ]
