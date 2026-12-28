"""Unified HallucinationService for local single-port inference (4GB VRAM safe).

Self-contained inference pipeline supporting trained checkpoints in `outputs/models/`:
- `b2_evidence` (default): B1 XLM-R probabilities + lexical/NLI/symbolic features + LGBM + Temperature Scaling
- `b1_xlmr`: XLM-RoBERTa-base fine-tuned checkpoint (`outputs/models/b1_xlmr/best`)
- `b0_tfidf_svm`: Pure-CPU TF-IDF + Calibrated LinearSVC (`outputs/models/b0_tfidf_svm/model.joblib`)

Key built-in safeguards:
- At most 1 GPU Transformer model is kept resident in VRAM; switching models frees the
  previous model and calls `torch.cuda.empty_cache()`.
- Explicit fallback chain on CUDA OOM / runtime errors (`b2_evidence` -> `b1_xlmr` -> `b0_tfidf_svm`).
- Built-in `transformers` v5 tokenizer compatibility (`compat_prepare_for_model` without recursion).
- Built-in safe Vietnamese number parser (`safe_parse_number`) that safely skips multi-dot
  version/section strings such as `"10.6.1"`.
"""
from __future__ import annotations

import gc
import json
import logging
import math
import re
import threading
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np

from app.config import (
    AppConfig,
    ROOT_DIR,
    has_real_safetensors,
    settings as default_settings,
)

logger = logging.getLogger("veriground.pipeline")

LABELS: tuple[str, str, str] = ("no", "intrinsic", "extrinsic")
SUPPORTED_MODELS: tuple[str, ...] = ("b2_evidence", "b1_xlmr", "b0_tfidf_svm")

_COMMON_SENTENCE_STARTERS: frozenset[str] = frozenset(
    {
        "nếu", "theo", "trong", "tuy", "ngoài", "đối", "khi", "sau", "trước",
        "từ", "với", "về", "tại", "để", "nhưng", "do", "vì", "bởi", "mọi",
        "các", "những", "một", "hai", "ba", "này", "đó", "đây", "hiện",
        "ngày", "tháng", "năm", "người", "khách", "hệ", "công", "sản",
        "dịch", "ngân", "khoản", "mức", "tổng", "bên", "điều", "chính",
        "văn", "tài", "thông", "kết", "báo", "trường", "thời", "phạm",
    }
)
_TOKEN_SPLIT_RE = re.compile(r"[^\s,;:\(\)\[\]\{\}\"'!?]+")


def _is_cap_entity_token(tok: str) -> bool:
    clean = tok.strip(".")
    if not clean or any(ch.isdigit() for ch in clean):
        return False
    # All-caps acronym >= 2 letters (e.g., ISO, KPI, TP.HCM, VNĐ)
    alpha_only = "".join(ch for ch in clean if ch.isalpha())
    if len(alpha_only) >= 2 and alpha_only.isupper():
        return True
    # Title-case alphabetic word (starts uppercase, remaining lowercase)
    if len(clean) >= 1 and clean[0].isupper() and clean.isalpha():
        return len(clean) == 1 or clean[1:].islower()
    return False


def _extract_new_proper_entities(context: str, response: str) -> list[str]:
    """Extract consecutive capitalized proper-noun tokens (1..4 words) absent from context."""
    ctx_lower = (context or "").lower()
    candidates: list[str] = []
    # Split by sentence/clause punctuation so phrases don't cross boundaries
    for seg in re.split(r"[,.;:!?\n\r()\[\]{}\"']+", response or ""):
        tokens = [m.group(0) for m in _TOKEN_SPLIT_RE.finditer(seg)]
        n = len(tokens)
        i = 0
        while i < n:
            if _is_cap_entity_token(tokens[i]):
                run = [tokens[i]]
                j = i + 1
                while j < n and len(run) < 4 and _is_cap_entity_token(tokens[j]):
                    run.append(tokens[j])
                    j += 1
                # Drop leading common starter if followed by nothing else or at sentence start
                if len(run) == 1:
                    w = run[0]
                    alpha = "".join(ch for ch in w if ch.isalpha())
                    is_acronym = len(alpha) >= 2 and alpha.isupper()
                    if not is_acronym and (i == 0 or w.lower() in _COMMON_SENTENCE_STARTERS or len(w) <= 1):
                        i = j
                        continue
                phrase = " ".join(run).strip()
                if phrase and phrase.lower() not in ctx_lower:
                    candidates.append(phrase)
                i = j
            else:
                i += 1
    return candidates


def _build_evidence_signals(
    *,
    context: str,
    response: str,
    claims: list[dict[str, Any]],
    sym: dict[str, Any],
    sn: dict[str, Any],
    used_model: str,
) -> dict[str, Any]:
    """Build normalized evidence_signals block from existing pipeline outputs (no prediction change)."""
    if used_model == "b0_tfidf_svm":
        contradiction_score: float | None = None
    else:
        claim_cons = [
            float(c["nli_contradiction"])
            for c in claims
            if isinstance(c.get("nli_contradiction"), (int, float))
        ]
        if claim_cons:
            contradiction_score = round(max(claim_cons), 4)
        elif isinstance(sn.get("nli_contradiction_max"), (int, float)):
            contradiction_score = round(float(sn["nli_contradiction_max"]), 4)
        else:
            contradiction_score = None

    semantic_similarity = round(float(sn.get("semantic_similarity", 0.0)), 4)

    seen: set[str] = set()
    new_entities_all: list[str] = []

    def _add_entity(raw_ent: str) -> None:
        cleaned = (raw_ent or "").strip(" ,.;:()[]{}\"'")
        if not cleaned or len(cleaned) > 64:
            return
        key = cleaned.lower()
        if key in seen:
            return
        seen.add(key)
        new_entities_all.append(cleaned)

    # 1. Prioritize mismatched numbers from claim alignment
    for c in claims:
        for num in c.get("mismatch_numbers") or []:
            _add_entity(str(num))

    # 2. Extract strict consecutive capitalized proper-noun phrases / acronyms absent from context
    for cand in _extract_new_proper_entities(context, response):
        _add_entity(cand)

    return {
        "contradiction_score": contradiction_score,
        "semantic_similarity": semantic_similarity,
        "new_entities_count": len(new_entities_all),
        "new_entities": new_entities_all[:8],
    }

# ---------------------------------------------------------------------------
# 1. Safe Vietnamese Number Parser (skips multi-dot version tokens like "10.6.1")
# ---------------------------------------------------------------------------

_THOUSAND_DOT_RE = re.compile(r"^\d{1,3}(?:\.\d{3})+$")
_THOUSAND_COMMA_RE = re.compile(r"^\d{1,3}(?:,\d{3})+$")
_HAS_DIGIT_RE = re.compile(r"\d")


def safe_parse_number(raw: str, *, prefer_decimal: bool = False) -> float | None:
    """Safely parse Vietnamese/international numeric strings; return None for invalid strings.

    Strings with multiple dots or commas that are NOT valid thousand-grouped integers
    (e.g., version/section strings like `"10.6.1"`, `"1.2.3.4"`) return `None` instead
    of raising `ValueError` or mis-parsing as integers.
    """
    s = (raw or "").strip()
    if not s:
        return None

    has_dot = "." in s
    has_comma = "," in s

    try:
        if not has_dot and not has_comma:
            return float(s)

        if has_dot and not has_comma:
            if s.count(".") >= 2:
                if _THOUSAND_DOT_RE.match(s):
                    return float(s.replace(".", ""))
                return None  # Ignore version/clause numbers like "10.6.1"
            if not prefer_decimal and _THOUSAND_DOT_RE.match(s):
                return float(s.replace(".", ""))
            return float(s)

        if has_comma and not has_dot:
            if s.count(",") >= 2:
                if _THOUSAND_COMMA_RE.match(s):
                    return float(s.replace(",", ""))
                return None
            if _THOUSAND_COMMA_RE.match(s):
                return float(s.replace(",", ""))
            return float(s.replace(",", "."))

        # Both '.' and ',' present
        if s.rfind(",") > s.rfind("."):
            int_part, dec_part = s.rsplit(",", 1)
            if "." in int_part and not _THOUSAND_DOT_RE.match(int_part):
                return None
            return float(int_part.replace(".", "") + "." + dec_part)
        int_part, dec_part = s.rsplit(".", 1)
        if "," in int_part and not _THOUSAND_COMMA_RE.match(int_part):
            return None
        return float(int_part.replace(",", "") + "." + dec_part)
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# 2. Transformers v5 Compatibility (Smart Truncation + prepare_for_model)
# ---------------------------------------------------------------------------

_SPECIAL_PROBE_CACHE: dict[tuple[int, bool], list[int]] = {}


def compat_prepare_for_model(
    tokenizer: Any,
    ids: Sequence[int],
    pair_ids: Sequence[int] | None = None,
    *,
    add_special_tokens: bool = True,
    padding: bool | str = False,
    truncation: bool | str = False,
    max_length: int | None = None,
    return_attention_mask: bool = True,
) -> dict[str, list[int]]:
    """Transformers v4/v5 compatible `prepare_for_model` replacement (never recurses)."""
    native = getattr(tokenizer, "prepare_for_model", None)
    if callable(native):
        encoded = native(
            list(ids),
            pair_ids=list(pair_ids) if pair_ids is not None else None,
            add_special_tokens=add_special_tokens,
            padding=padding,
            truncation=truncation,
            max_length=max_length,
            return_attention_mask=return_attention_mask,
        )
        return {
            "input_ids": list(encoded["input_ids"]),
            "attention_mask": list(encoded["attention_mask"]),
        }

    seq_a = list(ids)
    seq_b = list(pair_ids) if pair_ids is not None else None

    if add_special_tokens:
        key = (id(tokenizer), seq_b is not None)
        if key not in _SPECIAL_PROBE_CACHE:
            if seq_b is None:
                _SPECIAL_PROBE_CACHE[key] = list(tokenizer("", add_special_tokens=True)["input_ids"])
            else:
                _SPECIAL_PROBE_CACHE[key] = list(tokenizer("", "", add_special_tokens=True)["input_ids"])
        probe = _SPECIAL_PROBE_CACHE[key]
        n_special = len(probe)
    else:
        probe = []
        n_special = 0

    if truncation and max_length is not None:
        budget = max(int(max_length) - n_special, 0)
        if seq_b is None:
            seq_a = seq_a[:budget]
        else:
            overflow = len(seq_a) + len(seq_b) - budget
            if overflow > 0:
                if truncation == "only_first":
                    seq_a = seq_a[: max(len(seq_a) - overflow, 0)]
                elif truncation == "only_second":
                    seq_b = seq_b[: max(len(seq_b) - overflow, 0)]
                else:
                    for _ in range(overflow):
                        if len(seq_a) >= len(seq_b) and seq_a:
                            seq_a.pop()
                        elif seq_b:
                            seq_b.pop()

    if not add_special_tokens:
        input_ids = seq_a + (seq_b if seq_b is not None else [])
    elif seq_b is None:
        input_ids = ([probe[0]] + seq_a + probe[1:]) if len(probe) >= 2 else (seq_a + probe)
    elif len(probe) == 4:
        # RoBERTa / XLM-RoBERTa / PhoBERT: <s> A </s></s> B </s>
        input_ids = [probe[0]] + seq_a + [probe[1], probe[2]] + seq_b + [probe[3]]
    elif len(probe) == 3:
        # BERT-style: [CLS] A [SEP] B [SEP]
        input_ids = [probe[0]] + seq_a + [probe[1]] + seq_b + [probe[2]]
    else:
        input_ids = seq_a + seq_b

    attention_mask = [1] * len(input_ids)

    if padding == "max_length" and max_length is not None and len(input_ids) < int(max_length):
        pad_len = int(max_length) - len(input_ids)
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        input_ids = input_ids + [pad_id] * pad_len
        attention_mask = attention_mask + [0] * pad_len

    return {"input_ids": input_ids, "attention_mask": attention_mask}


def smart_truncate_pair(
    tokenizer: Any,
    context: str,
    prompt: str,
    response: str,
    *,
    max_length: int = 512,
    min_context_tokens: int = 220,
) -> dict[str, list[int]]:
    """Smart Truncation matching B1 training: preserve Prompt+Response, trim tail of Context."""
    clean_prompt = (prompt or "").strip()
    clean_response = (response or "").strip()
    pr_text = f"PRM: {clean_prompt} \nRSP: {clean_response}" if clean_prompt else f"RSP: {clean_response}"
    ctx_text = f"CTX: {(context or '').strip()}"

    pr_ids: list[int] = list(tokenizer.encode(pr_text, add_special_tokens=False))
    ctx_ids: list[int] = list(tokenizer.encode(ctx_text, add_special_tokens=False))

    num_special_fn = getattr(tokenizer, "num_special_tokens_to_add", None)
    num_special = int(num_special_fn(pair=True)) if callable(num_special_fn) else 4
    budget = max(16, int(max_length) - num_special)

    max_pr = max(32, budget - int(min_context_tokens))
    if len(pr_ids) > max_pr:
        pr_ids = pr_ids[:max_pr]

    remaining_ctx = max(0, budget - len(pr_ids))
    if len(ctx_ids) > remaining_ctx:
        ctx_ids = ctx_ids[:remaining_ctx]

    return compat_prepare_for_model(
        tokenizer,
        pr_ids,
        ctx_ids,
        truncation=False,
        max_length=max_length,
        return_attention_mask=True,
    )


# ---------------------------------------------------------------------------
# 3. Lightweight Self-Contained Feature & Symbolic Signal Extractors (CPU)
# ---------------------------------------------------------------------------

_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_CONTENT_WORD_RE = re.compile(r"[a-zà-ỹđ0-9]{2,}")
_NUM_SIMPLE_RE = re.compile(r"\b\d+(?:[.,]\d+)?%?\b")
_ABBREV_PROTECT_RE = re.compile(
    r"\b(TP|P|Q|TX|TT|ThS|TS|PGS|GS|ĐH|Điều|Khoản|Mục|Số|Mr|Mrs|Ms|Dr)\.\s*",
    re.IGNORECASE,
)
_VND_MULTIPLIER_MAP: dict[str, float] = {
    "tỷ": 1_000_000_000.0,
    "tỉ": 1_000_000_000.0,
    "triệu": 1_000_000.0,
    "tr": 1_000_000.0,
    "nghìn": 1_000.0,
    "ngàn": 1_000.0,
    "k": 1_000.0,
}
_CURRENCY_MULT_RE = re.compile(
    r"\b(\d+(?:[.,]\d+)*)\s*(tỷ|tỉ|triệu|tr|nghìn|ngàn|k)\b(?:\s*(?:đồng|vnđ|vnd|đ|₫))?"
)
_CURRENCY_VND_RE = re.compile(r"\b(\d+(?:[.,]\d+)*)\s*(?:đồng|vnđ|vnd|đ|₫)(?!\w)")
_CURRENCY_FX_RE = re.compile(r"(?:(\$|€)\s*(\d+(?:[.,]\d+)*)|\b(\d+(?:[.,]\d+)*)\s*(usd|eur)\b)")
_DATE_VN_FULL_RE = re.compile(r"(?:ngày\s+)?(\d{1,2})\s+tháng\s+(\d{1,2})\s+năm\s+((?:19|20)\d{2})\b")
_DATE_VN_DM_RE = re.compile(r"ngày\s+(\d{1,2})\s+tháng\s+(\d{1,2})\b(?!\s+năm)")
_DATE_VN_MY_RE = re.compile(r"tháng\s+(\d{1,2})\s*(?:năm|/|-)\s*((?:19|20)\d{2})\b")
_DATE_ISO_RE = re.compile(r"\b((?:19|20)\d{2})-(\d{1,2})-(\d{1,2})\b")
_DATE_DMY_RE = re.compile(r"\b(\d{1,2})[/.-](\d{1,2})[/.-]((?:19|20)\d{2})\b(?!/)")
_DATE_YEAR_RE = re.compile(r"\bnăm\s+((?:19|20)\d{2})\b")
_LEGAL_DECREE_RE = re.compile(r"\b\d+/\d{4}/[a-zà-ỹđ]+(?:-[a-zà-ỹđ]+)*\b")
_PERCENT_RE = re.compile(r"\b(\d+(?:[.,]\d+)?)\s*(?:%|phần\s+trăm\b)")
_PLAIN_NUM_RE = re.compile(r"\b(\d+(?:[.,]\d+)*)\b")
_ENTITY_TOKEN_RE = re.compile(r"[^\s,;:.!?()\"'“”\[\]]+")

_NEGATION_CUES: tuple[str, ...] = (
    "không phải",
    "không được",
    "không áp dụng",
    "không bao gồm",
    "không hỗ trợ",
    "không có",
    "không",
    "chưa",
    "chẳng",
    "miễn trừ",
    "miễn",
    "ngoại trừ",
    "trừ trường hợp",
    "bãi bỏ",
    "chấm dứt",
    "hủy bỏ",
    "nghiêm cấm",
    "cấm",
    "từ chối",
    "vô hiệu",
)
_FREE_CUES: tuple[str, ...] = ("miễn phí", "không thu phí")
_PAID_CUES: tuple[str, ...] = ("thu phí", "có phí", "tính phí")
_UPPER_CUES: tuple[str, ...] = ("tối đa", "nhiều nhất", "không quá", "không vượt quá")
_LOWER_CUES: tuple[str, ...] = ("tối thiểu", "ít nhất", "không dưới")

_VN_STOPWORDS: frozenset[str] = frozenset(
    {
        "là", "và", "của", "cho", "với", "tại", "trong", "các", "những", "một",
        "được", "theo", "này", "đó", "khi", "nếu", "thì", "để", "về", "từ",
        "đến", "có", "sẽ", "đã", "đang", "bị", "do", "vì", "nhưng", "hoặc",
        "cũng", "rất", "chỉ", "lại", "còn", "mà", "như", "sau", "trước", "trên", "dưới",
    }
)
_ENTITY_STOPWORDS: frozenset[str] = frozenset(
    {
        "theo", "tuy", "nhiên", "ngoài", "ra", "đơn", "vị", "này", "ngân", "hàng",
        "công", "ty", "quy", "định", "điều", "khoản", "mục", "nghị", "thông", "tư",
        "luật", "chính", "sách", "khách", "sản", "phẩm", "dịch", "vụ", "ngày",
        "tháng", "năm", "thời", "hạn", "mức", "phí", "lãi", "suất", "tổng", "số",
        "trường", "hợp", "từ", "đến", "trong", "tại", "của", "cho", "với", "khi",
        "nếu", "nhưng", "chương", "trình", "hợp", "tác", "tập", "đoàn",
        "vnd", "vnđ", "usd", "eur", "tp", "tp.",
    }
)


def _split_sentences(text: str) -> list[str]:
    if not text or not text.strip():
        return []
    protected = _ABBREV_PROTECT_RE.sub(lambda m: m.group(0).replace(".", "\uE000"), text)
    # Protect all dots between digits (decimals like 8.2 and multi-dot versions like 10.6.1)
    protected = re.sub(r"(?<=\d)\.(?=\d)", "\uE000", protected)
    parts = [p.replace("\uE000", ".").strip() for p in re.split(r"(?<=[.!?])\s+|\n+", protected)]
    out = [p for p in parts if p]
    return out or [text.strip()]


def _tokenize_words(text: str) -> list[str]:
    return _WORD_RE.findall(unicodedata.normalize("NFKC", text or "").lower())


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


def _overlaps(span: tuple[int, int], used: list[tuple[int, int]]) -> bool:
    s, e = span
    return any(s < ue and e > us for us, ue in used)


def _has_phrase(lowered: str, phrases: tuple[str, ...]) -> bool:
    n = len(lowered)
    for phrase in phrases:
        start = lowered.find(phrase)
        while start != -1:
            end = start + len(phrase)
            left_ok = start == 0 or not lowered[start - 1].isalnum()
            right_ok = end == n or not lowered[end].isalnum()
            if left_ok and right_ok:
                return True
            start = lowered.find(phrase, start + 1)
    return False


def _extract_currencies_safe(lowered: str) -> tuple[list[tuple[str, float]], list[tuple[int, int]]]:
    if not _HAS_DIGIT_RE.search(lowered):
        return [], []
    currencies: list[tuple[str, float]] = []
    spans: list[tuple[int, int]] = []

    for m in _CURRENCY_MULT_RE.finditer(lowered):
        val = safe_parse_number(m.group(1), prefer_decimal=True)
        if val is None:
            continue
        currencies.append(("VND", val * _VND_MULTIPLIER_MAP[m.group(2)]))
        spans.append(m.span())

    if "đ" in lowered or "vnd" in lowered or "₫" in lowered:
        for m in _CURRENCY_VND_RE.finditer(lowered):
            span = m.span()
            if _overlaps(span, spans):
                continue
            val = safe_parse_number(m.group(1), prefer_decimal=False)
            if val is None:
                continue
            currencies.append(("VND", val))
            spans.append(span)

    if "$" in lowered or "€" in lowered or "usd" in lowered or "eur" in lowered:
        for m in _CURRENCY_FX_RE.finditer(lowered):
            span = m.span()
            if _overlaps(span, spans):
                continue
            if m.group(1):
                code = "USD" if m.group(1) == "$" else "EUR"
                val = safe_parse_number(m.group(2), prefer_decimal=False)
            else:
                code = m.group(4).upper()
                val = safe_parse_number(m.group(3), prefer_decimal=False)
            if val is None:
                continue
            currencies.append((code, val))
            spans.append(span)

    return currencies, spans


def _extract_dates_safe(lowered: str) -> tuple[list[tuple[int | None, int | None, int | None]], list[tuple[int, int]]]:
    if not _HAS_DIGIT_RE.search(lowered):
        return [], []
    dates: list[tuple[int | None, int | None, int | None]] = []
    spans: list[tuple[int, int]] = []
    excluded = [m.span() for m in _LEGAL_DECREE_RE.finditer(lowered)] if "/" in lowered else []

    def _add(y: int | None, mo: int | None, d: int | None, span: tuple[int, int]) -> None:
        if _overlaps(span, spans) or (excluded and _overlaps(span, excluded)):
            return
        if mo is not None and not (1 <= mo <= 12):
            return
        if d is not None and not (1 <= d <= 31):
            return
        dates.append((y, mo, d))
        spans.append(span)

    if "tháng" in lowered:
        for m in _DATE_VN_FULL_RE.finditer(lowered):
            _add(int(m.group(3)), int(m.group(2)), int(m.group(1)), m.span())
        for m in _DATE_VN_DM_RE.finditer(lowered):
            _add(None, int(m.group(2)), int(m.group(1)), m.span())
        for m in _DATE_VN_MY_RE.finditer(lowered):
            _add(int(m.group(2)), int(m.group(1)), None, m.span())
    if "-" in lowered:
        for m in _DATE_ISO_RE.finditer(lowered):
            _add(int(m.group(1)), int(m.group(2)), int(m.group(3)), m.span())
    if "/" in lowered or "-" in lowered or "." in lowered:
        for m in _DATE_DMY_RE.finditer(lowered):
            _add(int(m.group(3)), int(m.group(2)), int(m.group(1)), m.span())
    if "năm" in lowered:
        for m in _DATE_YEAR_RE.finditer(lowered):
            _add(int(m.group(1)), None, None, m.span())

    return dates, spans


def _dates_compatible(
    a: tuple[int | None, int | None, int | None],
    b: tuple[int | None, int | None, int | None],
) -> bool:
    for va, vb in zip(a, b):
        if va is not None and vb is not None and va != vb:
            return False
    return True


def _extract_pcts_and_nums_safe(
    lowered: str, consumed: Sequence[tuple[int, int]]
) -> tuple[list[float], list[float]]:
    if not _HAS_DIGIT_RE.search(lowered):
        return [], []
    used = list(consumed)
    if "/" in lowered:
        used.extend(m.span() for m in _LEGAL_DECREE_RE.finditer(lowered))

    pcts: list[float] = []
    if "%" in lowered or "phần trăm" in lowered:
        for m in _PERCENT_RE.finditer(lowered):
            span = m.span()
            if _overlaps(span, used):
                continue
            val = safe_parse_number(m.group(1), prefer_decimal=True)
            if val is not None:
                pcts.append(val)
            used.append(span)

    nums: list[float] = []
    for m in _PLAIN_NUM_RE.finditer(lowered):
        span = m.span()
        if _overlaps(span, used):
            continue
        val = safe_parse_number(m.group(1), prefer_decimal=False)
        if val is not None:
            nums.append(val)
        used.append(span)

    return pcts, nums


def _extract_entities(raw_text: str) -> list[str]:
    matches = list(_ENTITY_TOKEN_RE.finditer(raw_text or ""))
    entities: list[str] = []
    seen: set[str] = set()
    n = len(matches)
    i = 0

    def _is_acronym(tok: str) -> bool:
        if len(tok) < 2:
            return False
        has_up = False
        for ch in tok:
            if ch.isupper():
                has_up = True
            elif not (ch.isdigit() or ch in "-/"):
                return False
        return has_up

    def _is_cap(tok: str) -> bool:
        return len(tok) >= 2 and tok[0].isupper() and any(ch.isalpha() for ch in tok)

    def _add(val: str) -> None:
        cleaned = val.strip()
        low = cleaned.lower()
        if len(cleaned) < 2 or low in _ENTITY_STOPWORDS or low in seen:
            return
        seen.add(low)
        entities.append(cleaned)

    while i < n:
        tok = matches[i].group(0)
        if _is_acronym(tok):
            _add(tok)
            i += 1
            continue
        if _is_cap(tok):
            j = i + 1
            while j < n:
                nxt = matches[j].group(0)
                if raw_text[matches[j - 1].end() : matches[j].start()].strip() != "":
                    break
                if _is_cap(nxt) and not _is_acronym(nxt):
                    j += 1
                else:
                    break
            seq = [matches[k].group(0) for k in range(i, j)]
            if len(seq) >= 2:
                s_idx = 0
                while s_idx < len(seq) - 1 and seq[s_idx].lower() in _ENTITY_STOPWORDS:
                    s_idx += 1
                if any(w.lower() not in _ENTITY_STOPWORDS for w in seq[s_idx:]):
                    _add(" ".join(seq[s_idx:]))
            elif i > 0 and tok.lower() not in _ENTITY_STOPWORDS:
                prefix = raw_text[max(0, matches[i].start() - 2) : matches[i].start()]
                if ":" not in prefix and "-" not in prefix and "•" not in prefix:
                    _add(tok)
            i = j
            continue
        i += 1
    return entities


def extract_symbolic_signals(context: str, response: str) -> dict[str, Any]:
    """Compute symbolic contradiction & unmatched entity signals safely (< 2 ms)."""
    rsp_norm = unicodedata.normalize("NFKC", response or "").lower()
    ctx_norm = unicodedata.normalize("NFKC", context or "").lower()

    rsp_curr, rsp_c_spans = _extract_currencies_safe(rsp_norm)
    ctx_curr, ctx_c_spans = _extract_currencies_safe(ctx_norm)
    rsp_free = _has_phrase(rsp_norm, _FREE_CUES)
    ctx_free = _has_phrase(ctx_norm, _FREE_CUES)
    if rsp_free and not rsp_curr:
        rsp_curr.append(("VND", 0.0))
    if ctx_free and not ctx_curr:
        ctx_curr.append(("VND", 0.0))

    currency_mismatch = False
    if rsp_curr and ctx_curr:
        currency_mismatch = any(
            not any(cc == rc and math.isclose(ca, ra, rel_tol=1e-6, abs_tol=1e-6) for cc, ca in ctx_curr)
            for rc, ra in rsp_curr
        )

    rsp_dates, rsp_d_spans = _extract_dates_safe(rsp_norm)
    ctx_dates, ctx_d_spans = _extract_dates_safe(ctx_norm)
    date_mismatch = False
    if rsp_dates and ctx_dates:
        date_mismatch = any(not any(_dates_compatible(rd, cd) for cd in ctx_dates) for rd in rsp_dates)

    rsp_pcts, rsp_nums = _extract_pcts_and_nums_safe(rsp_norm, rsp_c_spans + rsp_d_spans)
    ctx_pcts, ctx_nums = _extract_pcts_and_nums_safe(ctx_norm, ctx_c_spans + ctx_d_spans)
    numeric_mismatch = False
    if rsp_pcts and ctx_pcts:
        numeric_mismatch = any(
            not any(math.isclose(rp, cp, rel_tol=1e-6, abs_tol=1e-6) for cp in ctx_pcts) for rp in rsp_pcts
        )
    if not numeric_mismatch and rsp_nums and ctx_nums:
        numeric_mismatch = any(
            not any(math.isclose(rn, cn, rel_tol=1e-6, abs_tol=1e-6) for cn in ctx_nums) for rn in rsp_nums
        )

    # Negation & polarity flip
    rsp_toks = {t for t in _CONTENT_WORD_RE.findall(rsp_norm) if t not in _VN_STOPWORDS}
    ctx_toks = {t for t in _CONTENT_WORD_RE.findall(ctx_norm) if t not in _VN_STOPWORDS}
    overlap = len(rsp_toks & ctx_toks)
    has_overlap = overlap >= 2 or (bool(rsp_toks) and (overlap / len(rsp_toks)) >= 0.25)

    negation_flip = False
    if has_overlap:
        rsp_up, ctx_up = _has_phrase(rsp_norm, _UPPER_CUES), _has_phrase(ctx_norm, _UPPER_CUES)
        rsp_lo, ctx_lo = _has_phrase(rsp_norm, _LOWER_CUES), _has_phrase(ctx_norm, _LOWER_CUES)
        rsp_paid, ctx_paid = _has_phrase(rsp_norm, _PAID_CUES), _has_phrase(ctx_norm, _PAID_CUES)
        if (rsp_up and ctx_lo) or (rsp_lo and ctx_up):
            negation_flip = True
        elif (rsp_free and ctx_paid) or (rsp_paid and ctx_free):
            negation_flip = True
        else:
            rsp_neg = _has_phrase(rsp_norm, _NEGATION_CUES) or rsp_free
            ctx_neg = _has_phrase(ctx_norm, _NEGATION_CUES) or ctx_free
            if rsp_neg != ctx_neg:
                negation_flip = True

    unmatched_entities = [
        ent for ent in _extract_entities(response)
        if unicodedata.normalize("NFKC", ent).lower() not in ctx_norm
    ]

    ctx_num_set = set(_NUM_SIMPLE_RE.findall(context or ""))
    rsp_num_set = set(_NUM_SIMPLE_RE.findall(response or ""))
    num_overlap = len(rsp_num_set & ctx_num_set) / len(rsp_num_set) if rsp_num_set else 1.0

    conflict_count = int(numeric_mismatch) + int(date_mismatch) + int(currency_mismatch) + int(negation_flip)
    return {
        "numeric_mismatch": numeric_mismatch,
        "date_mismatch": date_mismatch,
        "currency_mismatch": currency_mismatch,
        "negation_flip": negation_flip,
        "unmatched_entities": unmatched_entities,
        "unmatched_entity_count": float(len(unmatched_entities)),
        "number_overlap_ratio": round(num_overlap, 4),
        "symbolic_conflict_count": float(conflict_count),
    }


def extract_similarity_and_nli_features(
    context: str, prompt: str, response: str, sym: dict[str, Any]
) -> dict[str, float]:
    """Compute the exact 19 lexical-similarity + CPU-NLI features expected by B2."""
    ctx_toks = _tokenize_words(context)
    prm_toks = _tokenize_words(prompt)
    rsp_toks = _tokenize_words(response)

    ctx_set, rsp_set = set(ctx_toks), set(rsp_toks)
    ctx_cnt, prm_cnt, rsp_cnt = Counter(ctx_toks), Counter(prm_toks), Counter(rsp_toks)

    word_cos_ctx_rsp = _cosine_counter(ctx_cnt, rsp_cnt)
    word_cos_prm_rsp = _cosine_counter(prm_cnt, rsp_cnt)
    char3_cos_ctx_rsp = _cosine_counter(_char_ngrams(context, 3), _char_ngrams(response, 3))

    novel_tokens = rsp_set - ctx_set - set(prm_toks)
    novel_token_ratio = len(novel_tokens) / max(1, len(rsp_set))
    unigram_coverage = len(rsp_set & ctx_set) / max(1, len(rsp_set))

    rsp_bi = {(rsp_toks[i], rsp_toks[i + 1]) for i in range(len(rsp_toks) - 1)} if len(rsp_toks) >= 2 else set()
    ctx_bi = {(ctx_toks[i], ctx_toks[i + 1]) for i in range(len(ctx_toks) - 1)} if len(ctx_toks) >= 2 else set()
    bigram_overlap = len(rsp_bi & ctx_bi) / max(1, len(rsp_bi))

    ctx_sents = _split_sentences(context)
    rsp_c3 = _char_ngrams(response, 3)
    if not ctx_sents:
        sent_sims = [0.0]
    else:
        sent_sims = [
            0.55 * _cosine_counter(Counter(_tokenize_words(s)), rsp_cnt)
            + 0.45 * _cosine_counter(_char_ngrams(s, 3), rsp_c3)
            for s in ctx_sents
        ]
    sent_sims.sort(reverse=True)
    max_sent_sim = sent_sims[0]
    mean_top2_sent_sim = float(np.mean(sent_sims[:2]))
    min_sent_sim = sent_sims[-1]
    semantic_sim = float(0.45 * word_cos_ctx_rsp + 0.30 * char3_cos_ctx_rsp + 0.25 * max_sent_sim)

    # Claim-level CPU NLI proxy features
    claims = _split_sentences(response)
    ent_scores: list[float] = []
    con_scores: list[float] = []
    neu_scores: list[float] = []
    for claim in claims or [response]:
        c_sym = extract_symbolic_signals(context, claim) if len(claims) > 1 else sym
        c_toks = set(_tokenize_words(claim))
        c_cov = len(c_toks & ctx_set) / max(1, len(c_toks))
        c_nov = len(c_toks - ctx_set - set(prm_toks)) / max(1, len(c_toks))

        contra = 0.05
        if c_sym["numeric_mismatch"]:
            contra += 0.42
        if c_sym["date_mismatch"]:
            contra += 0.35
        if c_sym["currency_mismatch"]:
            contra += 0.30
        if c_sym["negation_flip"]:
            contra += 0.40
        contra = min(0.96, contra)

        neutral = min(0.94, 0.12 + 0.55 * c_nov + 0.14 * min(3, len(c_sym["unmatched_entities"])))
        if contra >= 0.45:
            neutral *= 0.45

        entail = max(0.02, min(0.95, 0.72 * c_cov + 0.28 * max_sent_sim - 0.55 * contra))
        total = max(1e-6, entail + contra + neutral)
        ent_scores.append(entail / total)
        con_scores.append(contra / total)
        neu_scores.append(neutral / total)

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
        "nli_entailment_max": round(max(ent_scores), 4),
        "nli_entailment_min": round(min(ent_scores), 4),
        "nli_contradiction_max": round(max(con_scores), 4),
        "nli_contradiction_mean": round(sum(con_scores) / len(con_scores), 4),
        "nli_neutral_max": round(max(neu_scores), 4),
    }


def apply_temperature_scaling(probs: np.ndarray, temperature: float) -> np.ndarray:
    eps = 1e-7
    clipped = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)
    log_p = np.log(clipped) / max(1e-3, float(temperature))
    log_p = log_p - log_p.max(axis=1, keepdims=True)
    exp_p = np.exp(log_p)
    return exp_p / exp_p.sum(axis=1, keepdims=True)


def _normalize_probs(row: Sequence[float]) -> dict[str, float]:
    p_no = max(0.0, float(row[0]))
    p_int = max(0.0, float(row[1]))
    p_ext = max(0.0, float(row[2]))
    total = p_no + p_int + p_ext
    if total <= 0.0:
        return {"no": 1.0, "intrinsic": 0.0, "extrinsic": 0.0}
    r_no = round(p_no / total, 6)
    r_int = round(p_int / total, 6)
    r_ext = round(max(0.0, min(1.0, 1.0 - r_no - r_int)), 6)
    return {"no": r_no, "intrinsic": r_int, "extrinsic": r_ext}


def _extract_numeric_tokens(text: str) -> list[tuple[str, str, float]]:
    """Extract `(raw_display, kind, normalized_value)` safely using `safe_parse_number`.

    `kind` is `'currency:<CODE>'`, `'percent'`, or `'number'`.
    Multi-dot version strings like `'10.6.1'` are safely ignored.
    """
    lowered = unicodedata.normalize("NFKC", text or "").lower()
    if not _HAS_DIGIT_RE.search(lowered):
        return []

    tokens: list[tuple[str, str, float]] = []
    used: list[tuple[int, int]] = []
    if "/" in lowered:
        used.extend(m.span() for m in _LEGAL_DECREE_RE.finditer(lowered))

    # Dates are excluded from plain numeric comparison (handled by date_mismatch)
    _, date_spans = _extract_dates_safe(lowered)
    used.extend(date_spans)

    for m in _CURRENCY_MULT_RE.finditer(lowered):
        span = m.span()
        if _overlaps(span, used):
            continue
        val = safe_parse_number(m.group(1), prefer_decimal=True)
        if val is None:
            continue
        tokens.append((m.group(0).strip(), "currency:VND", val * _VND_MULTIPLIER_MAP[m.group(2)]))
        used.append(span)

    if "đ" in lowered or "vnd" in lowered or "₫" in lowered:
        for m in _CURRENCY_VND_RE.finditer(lowered):
            span = m.span()
            if _overlaps(span, used):
                continue
            val = safe_parse_number(m.group(1), prefer_decimal=False)
            if val is None:
                continue
            tokens.append((m.group(0).strip(), "currency:VND", val))
            used.append(span)

    if "$" in lowered or "€" in lowered or "usd" in lowered or "eur" in lowered:
        for m in _CURRENCY_FX_RE.finditer(lowered):
            span = m.span()
            if _overlaps(span, used):
                continue
            if m.group(1):
                code = "USD" if m.group(1) == "$" else "EUR"
                val = safe_parse_number(m.group(2), prefer_decimal=False)
            else:
                code = m.group(4).upper()
                val = safe_parse_number(m.group(3), prefer_decimal=False)
            if val is None:
                continue
            tokens.append((m.group(0).strip(), f"currency:{code}", val))
            used.append(span)

    if "%" in lowered or "phần trăm" in lowered:
        for m in _PERCENT_RE.finditer(lowered):
            span = m.span()
            if _overlaps(span, used):
                continue
            val = safe_parse_number(m.group(1), prefer_decimal=True)
            if val is None:
                continue
            tokens.append((m.group(0).strip(), "percent", val))
            used.append(span)

    for m in _PLAIN_NUM_RE.finditer(lowered):
        span = m.span()
        if _overlaps(span, used):
            continue
        val = safe_parse_number(m.group(1), prefer_decimal=False)
        if val is None:
            continue
        tokens.append((m.group(1).strip(), "number", val))
        used.append(span)

    return tokens


def build_focused_context(
    context: str,
    response: str,
    prompt: str = "",
    *,
    word_threshold: int = 220,
    max_words: int = 310,
) -> tuple[str, int, bool]:
    """Retrieve top relevant context sentences per claim when context exceeds `word_threshold` words."""
    clean_ctx = (context or "").strip()
    ctx_word_count = len(clean_ctx.split()) if clean_ctx else 0
    if ctx_word_count <= word_threshold:
        return clean_ctx, ctx_word_count, False

    ctx_sents = _split_sentences(clean_ctx)
    # Fallback chunking for unpunctuated walls of text
    if len(ctx_sents) <= 2:
        words = clean_ctx.split()
        chunk_size = 55
        step = 45
        ctx_sents = [
            " ".join(words[i : i + chunk_size])
            for i in range(0, len(words), step)
            if words[i : i + chunk_size]
        ]
    if not ctx_sents:
        return clean_ctx, ctx_word_count, False

    sent_meta = [
        (
            idx,
            sent,
            {t for t in _tokenize_words(sent) if t not in _VN_STOPWORDS},
            _char_ngrams(sent, 3),
            {kind for _, kind, _ in _extract_numeric_tokens(sent)},
            len(sent.split()),
        )
        for idx, sent in enumerate(ctx_sents)
    ]

    queries = _split_sentences(response or "")[:12]
    clean_prm = (prompt or "").strip()
    if clean_prm:
        queries.append(clean_prm)
    if not queries:
        queries = [clean_ctx[:200]]

    best_score_by_idx: dict[int, float] = {idx: 0.0 for idx in range(len(ctx_sents))}
    priority_indices: list[int] = []

    for q in queries:
        q_words = {t for t in _tokenize_words(q) if t not in _VN_STOPWORDS}
        if not q_words:
            q_words = set(_tokenize_words(q))
        q_c3 = _char_ngrams(q, 3)
        q_num_kinds = {kind for _, kind, _ in _extract_numeric_tokens(q)}

        scored: list[tuple[float, int]] = []
        for idx, _sent, s_words, s_c3, s_num_kinds, _wc in sent_meta:
            tok_cov = len(q_words & s_words) / max(1, len(q_words)) if q_words else 0.0
            c3_cos = _cosine_counter(q_c3, s_c3)
            num_bonus = 0.12 if (q_num_kinds and (q_num_kinds & s_num_kinds)) else 0.0
            score = 0.58 * tok_cov + 0.42 * c3_cos + num_bonus
            scored.append((score, idx))
            if score > best_score_by_idx[idx]:
                best_score_by_idx[idx] = score

        scored.sort(key=lambda x: x[0], reverse=True)
        for _sc, top_idx in scored[:2]:
            if top_idx not in priority_indices:
                priority_indices.append(top_idx)

    # Sort all candidate indices: top-per-claim first (by score), then neighbor context
    ranked_indices = sorted(
        range(len(ctx_sents)),
        key=lambda i: (1 if i in priority_indices else 0, best_score_by_idx[i]),
        reverse=True,
    )

    selected: set[int] = set()
    used_words = 0

    def _try_add(idx: int) -> bool:
        nonlocal used_words
        if idx in selected or idx < 0 or idx >= len(ctx_sents):
            return False
        wc = sent_meta[idx][5]
        if selected and used_words + wc > max_words:
            return False
        selected.add(idx)
        used_words += wc
        return True

    for idx in ranked_indices:
        if not _try_add(idx):
            continue
        # Pull adjacent sentence for local coherence when budget allows
        if best_score_by_idx[idx] >= 0.30 and used_words < int(max_words * 0.78):
            if idx + 1 < len(ctx_sents) and best_score_by_idx.get(idx + 1, 0.0) >= 0.12:
                _try_add(idx + 1)
            elif idx - 1 >= 0 and best_score_by_idx.get(idx - 1, 0.0) >= 0.12:
                _try_add(idx - 1)
        if used_words >= max_words:
            break

    if not selected:
        selected.add(ranked_indices[0])

    ordered_sents = [ctx_sents[i] for i in sorted(selected)]
    focused = " ".join(ordered_sents).strip()
    return focused, ctx_word_count, True


def extract_claim_evidence_alignment(
    context: str,
    response: str,
    *,
    max_claims: int = 12,
) -> list[dict[str, Any]]:
    """Split `response` into up to `max_claims` sentences and align each to best context evidence."""
    claims = _split_sentences(response)[: max(1, int(max_claims))]
    if not claims:
        return []

    ctx_sents = _split_sentences(context)
    ctx_sent_meta = [
        (
            idx,
            sent,
            {t for t in _tokenize_words(sent) if t not in _VN_STOPWORDS},
            _char_ngrams(sent, 3),
        )
        for idx, sent in enumerate(ctx_sents)
    ]
    ctx_num_tokens = _extract_numeric_tokens(context)

    aligned: list[dict[str, Any]] = []
    for claim in claims:
        claim_words = {t for t in _tokenize_words(claim) if t not in _VN_STOPWORDS}
        if not claim_words:
            claim_words = set(_tokenize_words(claim))
        claim_c3 = _char_ngrams(claim, 3)

        scored_sents: list[tuple[float, int, str]] = []
        for idx, sent, s_words, s_c3 in ctx_sent_meta:
            tok_cov = len(claim_words & s_words) / max(1, len(claim_words)) if claim_words else 0.0
            c3_cos = _cosine_counter(claim_c3, s_c3)
            score = 0.60 * tok_cov + 0.40 * c3_cos
            scored_sents.append((score, idx, sent))

        scored_sents.sort(key=lambda x: x[0], reverse=True)
        if scored_sents:
            best_score, best_idx, best_sent = scored_sents[0]
            # Keep a compact 2-sentence NLI premise if a second sentence is also strongly relevant
            top_pair = [(best_idx, best_sent)]
            if len(scored_sents) > 1 and scored_sents[1][0] >= 0.25:
                top_pair.append((scored_sents[1][1], scored_sents[1][2]))
            top_pair.sort(key=lambda x: x[0])
            nli_premise = " ".join(s for _, s in top_pair)
        else:
            best_score, best_sent, nli_premise = 0.0, "", ""

        overlap_score = round(min(1.0, max(0.0, best_score)), 4)

        # Numeric & symbolic verification against best evidence + full context
        ev_for_sym = nli_premise if nli_premise else (best_sent if best_sent else context)
        sym = extract_symbolic_signals(ev_for_sym, claim)
        ev_num_tokens = _extract_numeric_tokens(ev_for_sym)
        ref_num_tokens = ev_num_tokens if ev_num_tokens else ctx_num_tokens

        mismatch_numbers: list[str] = []
        seen_raw: set[str] = set()
        for raw_tok, kind, val in _extract_numeric_tokens(claim):
            same_kind_refs = [rv for _, rk, rv in ref_num_tokens if rk == kind]
            if not same_kind_refs:
                same_kind_refs = [rv for _, rk, rv in ctx_num_tokens if rk == kind]
            if same_kind_refs:
                matched = any(math.isclose(val, rv, rel_tol=1e-6, abs_tol=1e-6) for rv in same_kind_refs)
                if not matched and raw_tok not in seen_raw:
                    seen_raw.add(raw_tok)
                    mismatch_numbers.append(raw_tok)

        has_conflict = (
            bool(mismatch_numbers)
            or bool(sym["numeric_mismatch"])
            or bool(sym["date_mismatch"])
            or bool(sym["currency_mismatch"])
            or bool(sym["negation_flip"])
        )

        if has_conflict:
            alignment = "conflict"
        elif overlap_score >= 0.42 and (not sym["unmatched_entities"] or overlap_score >= 0.58):
            alignment = "supported"
        else:
            alignment = "unverified"

        aligned.append(
            {
                "claim": claim,
                "evidence": best_sent,
                "_nli_premise": nli_premise,
                "alignment": alignment,
                "overlap_score": overlap_score,
                "mismatch_numbers": mismatch_numbers,
            }
        )
    return aligned


def decide_selective_prediction(
    confidence: float,
    *,
    high_threshold: float = 0.85,
    low_threshold: float = 0.60,
) -> tuple[str, str]:
    """Map calibrated probability confidence to commercial selective-prediction decision."""
    conf = float(confidence)
    if conf >= high_threshold:
        return "auto", "Độ tin cậy cao — chốt tự động"
    if conf >= low_threshold:
        return "needs_review", "Vùng giáp ranh — khuyến nghị người duyệt"
    return "abstain", "Chưa đủ căn cứ — không tự động chốt"


def apply_numeric_conflict_guardrail(
    *,
    label: str,
    probs: dict[str, float],
    claims: Sequence[dict[str, Any]],
    high_threshold: float,
    low_threshold: float,
    overlap_threshold: float = 0.65,
) -> tuple[str, float, dict[str, float], str, str, dict[str, Any]]:
    """Override false `no` predictions when a well-aligned claim has an explicit numeric conflict."""
    qualifying_mismatches: list[str] = []
    seen: set[str] = set()
    for claim_item in claims:
        if (
            claim_item.get("alignment") == "conflict"
            and float(claim_item.get("overlap_score", 0.0)) >= overlap_threshold
            and claim_item.get("mismatch_numbers")
        ):
            for num_str in claim_item["mismatch_numbers"]:
                cleaned = str(num_str).strip()
                if cleaned and cleaned not in seen:
                    seen.add(cleaned)
                    qualifying_mismatches.append(cleaned)

    if qualifying_mismatches and (
        label == "no" or (label == "intrinsic" and float(probs.get("intrinsic", 0.0)) < 0.72)
    ):
        raw_probs = dict(probs)
        target_int = min(0.98, max(0.72, float(probs.get("intrinsic", 0.0))))
        rem_budget = max(0.0, 1.0 - target_int)
        other_sum = float(probs.get("no", 0.0)) + float(probs.get("extrinsic", 0.0))
        if other_sum > 0.0:
            new_no = rem_budget * (float(probs.get("no", 0.0)) / other_sum)
            new_ext = rem_budget * (float(probs.get("extrinsic", 0.0)) / other_sum)
        else:
            new_no = rem_budget * 0.5
            new_ext = rem_budget * 0.5

        adjusted_probs = _normalize_probs([new_no, target_int, new_ext])
        new_label = "intrinsic"
        new_conf = max(adjusted_probs.values())
        decision = "auto" if new_conf >= high_threshold else "needs_review"
        mismatch_text = ", ".join(qualifying_mismatches)
        decision_reason = (
            f"Phát hiện xung đột số liệu trực tiếp ({mismatch_text}) — "
            "tự động chuyển sang Mâu thuẫn ngữ cảnh"
        )
        override_signals: dict[str, Any] = {
            "raw_probs": raw_probs,
            "numeric_conflict_override": True,
            "mismatch_numbers": qualifying_mismatches,
        }
        return new_label, new_conf, adjusted_probs, decision, decision_reason, override_signals

    confidence = float(probs.get(label, max(probs.values())))
    decision, decision_reason = decide_selective_prediction(
        confidence,
        high_threshold=high_threshold,
        low_threshold=low_threshold,
    )
    return label, confidence, probs, decision, decision_reason, {}


NLI_MODEL_NAME = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
NLI_CLAIM_CONFLICT_THRESHOLD = 0.82
NLI_OVERRIDE_CONTRADICTION_THRESHOLD = 0.94
NLI_OVERRIDE_ENTAILMENT_MAX = 0.12


def apply_semantic_conflict_guardrail(
    *,
    label: str,
    probs: dict[str, float],
    claims: Sequence[dict[str, Any]],
    high_threshold: float,
    low_threshold: float,
    contradiction_threshold: float = NLI_OVERRIDE_CONTRADICTION_THRESHOLD,
    entailment_max: float = NLI_OVERRIDE_ENTAILMENT_MAX,
    overlap_threshold: float = 0.25,
) -> tuple[str, float, dict[str, float], str, str, dict[str, Any]]:
    """Override false `no` predictions when claim-level NLI detects strong semantic contradiction."""
    has_strong_contradiction = False
    for claim_item in claims:
        nli_con = claim_item.get("nli_contradiction")
        nli_ent = claim_item.get("nli_entailment")
        ov = float(claim_item.get("overlap_score", 0.0))
        if (
            nli_con is not None
            and nli_ent is not None
            and float(nli_con) >= contradiction_threshold
            and float(nli_ent) <= entailment_max
            and ov >= overlap_threshold
        ):
            has_strong_contradiction = True
            break

    if has_strong_contradiction and (
        label == "no" or (label == "intrinsic" and float(probs.get("intrinsic", 0.0)) < 0.75)
    ):
        raw_probs = dict(probs)
        target_int = min(0.98, max(0.75, float(probs.get("intrinsic", 0.0))))
        rem_budget = max(0.0, 1.0 - target_int)
        other_sum = float(probs.get("no", 0.0)) + float(probs.get("extrinsic", 0.0))
        if other_sum > 0.0:
            new_no = rem_budget * (float(probs.get("no", 0.0)) / other_sum)
            new_ext = rem_budget * (float(probs.get("extrinsic", 0.0)) / other_sum)
        else:
            new_no = rem_budget * 0.5
            new_ext = rem_budget * 0.5

        adjusted_probs = _normalize_probs([new_no, target_int, new_ext])
        new_label = "intrinsic"
        new_conf = max(adjusted_probs.values())
        decision = "auto" if new_conf >= high_threshold else "needs_review"
        decision_reason = (
            "Phát hiện mâu thuẫn ngữ nghĩa trực tiếp ở cấp mệnh đề — "
            "tự động chuyển sang Mâu thuẫn ngữ cảnh"
        )
        override_signals: dict[str, Any] = {
            "raw_probs": raw_probs,
            "semantic_conflict_override": True,
        }
        return new_label, new_conf, adjusted_probs, decision, decision_reason, override_signals

    confidence = float(probs.get(label, max(probs.values())))
    decision, decision_reason = decide_selective_prediction(
        confidence,
        high_threshold=high_threshold,
        low_threshold=low_threshold,
    )
    return label, confidence, probs, decision, decision_reason, {}


def _is_gpu_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return (
        "out of memory" in msg
        or "cuda" in msg
        or "cublas" in msg
        or "cudnn" in msg
        or type(exc).__name__ == "OutOfMemoryError"
    )


# ---------------------------------------------------------------------------
# 4. HallucinationService (Single Unified Service + 4GB VRAM Guard)
# ---------------------------------------------------------------------------


class HallucinationService:
    """Single inference service loading trained checkpoints from `outputs/models/<model_id>`."""

    def __init__(self, cfg: AppConfig | None = None) -> None:
        self.cfg: AppConfig = cfg or default_settings
        self.models_dir: Path = self.cfg.models_path
        self._lock = threading.RLock()

        # Lightweight CPU artifacts (cached in RAM)
        self._cpu_artifacts: dict[str, Any] = {}

        # Active GPU Transformer encoder (strictly <= 1 in 4GB VRAM)
        self._gpu_model_id: str | None = None
        self._gpu_device: str | None = None
        self._gpu_model: Any = None
        self._gpu_tokenizer: Any = None
        self._gpu_trunc_cfg: tuple[int, int] = (512, 220)

        # Cached claim-level NLI model (reuses local HF cache, FP16 ~539MB VRAM)
        self._nli_device: str | None = None
        self._nli_model: Any = None
        self._nli_tokenizer: Any = None
        self._nli_idx_map: tuple[int, int, int] = (0, 1, 2)  # (entailment, neutral, contradiction)
        self._nli_unavailable: bool = False

        # Lazy-loaded V2 Commercial (Fast Commercial: Best Fold A + Best Fold B + Meta V2)
        self.models_v2_dir: Path = self.models_dir.parent / "models_v2"
        self._v2_bundle: dict[str, Any] | None = None
        self._v2_device: str | None = None
        self._v2_model_a: Any = None
        self._v2_tok_a: Any = None
        self._v2_model_b: Any = None
        self._v2_tok_b: Any = None
        self._v2_embedder: Any = None
        self._v2_embedder_unavailable: bool = False

        # Tunable NLI guardrail thresholds
        self.nli_claim_conflict_threshold: float = NLI_CLAIM_CONFLICT_THRESHOLD
        self.nli_override_contradiction_threshold: float = NLI_OVERRIDE_CONTRADICTION_THRESHOLD
        self.nli_override_entailment_max: float = NLI_OVERRIDE_ENTAILMENT_MAX

        # Live runtime settings (updated dynamically via POST /settings without restart)
        self.runtime_settings: dict[str, Any] = {
            "default_model": self.cfg.default_model,
            "auto_decision_threshold": float(self.cfg.high_conf_threshold),
            "enable_guardrails": True,
            "enable_long_doc_retrieval": True,
            "long_doc_word_threshold": 220,
        }

    def update_runtime_settings(self, rt: dict[str, Any]) -> None:
        with self._lock:
            self.runtime_settings.update(rt)

    def _resolve_v2_paths(self) -> tuple[Path, Path, Path] | None:
        bundle_path = self.models_v2_dir / "meta_v2_bundle.joblib"
        sum_a = self.models_v2_dir / "backbone_a_mdeberta" / "oof_summary.json"
        if not bundle_path.is_file() or not sum_a.is_file():
            return None
        sum_b_list = sorted(self.models_v2_dir.glob("backbone_b_*/oof_summary.json"))
        if not sum_b_list:
            return None
        try:
            raw_a = json.loads(sum_a.read_text(encoding="utf-8")).get("best_fold_dir", "")
            raw_b = json.loads(sum_b_list[0].read_text(encoding="utf-8")).get("best_fold_dir", "")
            if not raw_a or not raw_b:
                return None
            dir_a = Path(raw_a)
            if not dir_a.is_absolute() and not dir_a.exists():
                dir_a = ROOT_DIR / dir_a
            dir_b = Path(raw_b)
            if not dir_b.is_absolute() and not dir_b.exists():
                dir_b = ROOT_DIR / dir_b
            if (
                (dir_a / "config.json").is_file()
                and has_real_safetensors(dir_a)
                and (dir_b / "config.json").is_file()
                and has_real_safetensors(dir_b)
            ):
                return bundle_path, dir_a, dir_b
        except Exception:
            return None
        return None

    def available_models(self) -> list[str]:
        found: list[str] = []
        if self._resolve_v2_paths() is not None:
            found.append("v2_commercial")
        if self.models_dir.exists():
            b1_best = self.models_dir / "b1_xlmr" / "best"
            b1_ready = (b1_best / "config.json").is_file() and has_real_safetensors(b1_best)
            for child in sorted(self.models_dir.iterdir()):
                if not child.is_dir():
                    continue
                if child.name == "b0_tfidf_svm":
                    if (child / "model.joblib").is_file():
                        found.append(child.name)
                elif child.name == "b1_xlmr":
                    if b1_ready:
                        found.append(child.name)
                elif child.name == "b2_evidence":
                    # b2_evidence requires real b1_xlmr safetensors (not a 135-byte Git LFS pointer)
                    if (child / "model.joblib").is_file() and b1_ready:
                        found.append(child.name)
                else:
                    best_dir = child / "best"
                    if (best_dir / "config.json").is_file() and has_real_safetensors(best_dir):
                        found.append(child.name)
                    elif (child / "model.joblib").is_file():
                        found.append(child.name)
        return found

    def _resolve_device(self) -> str:
        desired = self.cfg.device.lower()
        if desired == "cpu":
            return "cpu"
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
        except Exception:
            pass
        return "cpu"

    def _release_v2_models(self) -> None:
        """Unload V2 Commercial GPU encoders and reclaim CUDA VRAM immediately."""
        for attr in ("_v2_model_a", "_v2_model_b"):
            mod = getattr(self, attr, None)
            if mod is not None:
                try:
                    mod.to("cpu")
                except Exception:
                    pass
                setattr(self, attr, None)
        self._v2_tok_a = None
        self._v2_tok_b = None
        self._v2_device = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                if hasattr(torch.cuda, "ipc_collect"):
                    torch.cuda.ipc_collect()
        except Exception:
            pass

    def _release_gpu_model(self) -> None:
        """Unload active GPU models and reclaim CUDA VRAM immediately."""
        if self._gpu_model is not None:
            try:
                self._gpu_model.to("cpu")
            except Exception:
                pass
            del self._gpu_model
            self._gpu_model = None
        if self._gpu_tokenizer is not None:
            del self._gpu_tokenizer
            self._gpu_tokenizer = None
        self._gpu_model_id = None
        self._gpu_device = None
        self._release_v2_models()
        if self._nli_model is not None:
            try:
                self._nli_model.to("cpu")
            except Exception:
                pass
            del self._nli_model
            self._nli_model = None
        if self._nli_tokenizer is not None:
            del self._nli_tokenizer
            self._nli_tokenizer = None
        self._nli_device = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                if hasattr(torch.cuda, "ipc_collect"):
                    torch.cuda.ipc_collect()
        except Exception:
            pass

    def _load_joblib_artifact(self, model_id: str) -> Any:
        if model_id in self._cpu_artifacts:
            return self._cpu_artifacts[model_id]
        path = self.models_dir / model_id / "model.joblib"
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        artifact = joblib.load(path)
        self._cpu_artifacts[model_id] = artifact
        return artifact

    def _ensure_encoder_loaded(self, encoder_id: str, device: str) -> tuple[Any, Any, int, int]:
        """Ensure only ONE encoder occupies GPU VRAM at any moment."""
        if (
            self._gpu_model is not None
            and self._gpu_model_id == encoder_id
            and self._gpu_device == device
        ):
            max_len, min_ctx = self._gpu_trunc_cfg
            return self._gpu_model, self._gpu_tokenizer, max_len, min_ctx

        # Release previous encoder (including V2 encoders) before loading a V1 encoder
        if self._v2_model_a is not None or self._v2_model_b is not None:
            self._release_v2_models()
        if self._gpu_model is not None:
            logger.info(
                "Switching encoder %s (%s) -> %s (%s); releasing VRAM.",
                self._gpu_model_id,
                self._gpu_device,
                encoder_id,
                device,
            )
            self._release_gpu_model()

        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        model_dir = self.models_dir / encoder_id
        best_dir = model_dir / "best" if (model_dir / "best").exists() else model_dir
        if not (best_dir / "config.json").exists():
            raise FileNotFoundError(f"HF encoder checkpoint not found: {best_dir}")

        cfg_file = model_dir / "config.json"
        cfg_data = json.loads(cfg_file.read_text(encoding="utf-8")) if cfg_file.exists() else {}
        max_len = int(cfg_data.get("max_length", 512))
        min_ctx = int(cfg_data.get("min_context_tokens", 220))

        tokenizer = AutoTokenizer.from_pretrained(str(best_dir), local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(str(best_dir), local_files_only=True)
        model.eval()
        if device == "cuda":
            model = model.to(dtype=torch.float16, device="cuda")
        else:
            model = model.to("cpu")

        self._gpu_model_id = encoder_id
        self._gpu_device = device
        self._gpu_model = model
        self._gpu_tokenizer = tokenizer
        self._gpu_trunc_cfg = (max_len, min_ctx)
        return model, tokenizer, max_len, min_ctx

    def _ensure_nli_loaded(self, device: str) -> tuple[Any, Any, tuple[int, int, int]] | None:
        """Lazy-load local cached mDeBERTa NLI model (FP16 on GPU, ~539MB VRAM)."""
        if self._nli_unavailable:
            return None
        if self._nli_model is not None and self._nli_device == device:
            return self._nli_model, self._nli_tokenizer, self._nli_idx_map

        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(NLI_MODEL_NAME, local_files_only=True)
            model = AutoModelForSequenceClassification.from_pretrained(
                NLI_MODEL_NAME, local_files_only=True
            )
            model.eval()
            if device == "cuda" and torch.cuda.is_available():
                model = model.to(dtype=torch.float16, device="cuda")
                actual_dev = "cuda"
            else:
                model = model.to("cpu")
                actual_dev = "cpu"

            id2label = getattr(model.config, "id2label", {}) or {}
            ent_idx, neu_idx, con_idx = 0, 1, 2
            for k, v in id2label.items():
                low = str(v).strip().lower()
                if "entail" in low:
                    ent_idx = int(k)
                elif "neut" in low:
                    neu_idx = int(k)
                elif "contra" in low:
                    con_idx = int(k)

            self._nli_model = model
            self._nli_tokenizer = tokenizer
            self._nli_device = actual_dev
            self._nli_idx_map = (ent_idx, neu_idx, con_idx)
            return model, tokenizer, (ent_idx, neu_idx, con_idx)
        except Exception as exc:
            logger.warning("Claim-level NLI model unavailable (%s: %s).", type(exc).__name__, exc)
            self._nli_unavailable = True
            return None

    def _score_claim_nli_batch(
        self,
        pairs: list[tuple[str, str]],
        *,
        device: str,
    ) -> list[tuple[float, float, float]]:
        """Batch-score (premise, hypothesis) pairs with cached NLI model -> (entailment, neutral, contradiction)."""
        if not pairs:
            return []
        loaded = self._ensure_nli_loaded(device)
        if loaded is None:
            return []
        model, tokenizer, (ent_idx, neu_idx, con_idx) = loaded

        import torch

        batch_size = 8 if self._nli_device == "cuda" else 8
        scores: list[tuple[float, float, float]] = []
        with torch.inference_mode():
            for start in range(0, len(pairs), batch_size):
                chunk = pairs[start : start + batch_size]
                premises = [p for p, _ in chunk]
                hyps = [h for _, h in chunk]
                enc = tokenizer(
                    premises,
                    hyps,
                    padding=True,
                    truncation=True,
                    max_length=256,
                    return_tensors="pt",
                )
                if self._nli_device == "cuda":
                    enc = {k: v.to("cuda") for k, v in enc.items()}
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        logits = model(**enc).logits
                else:
                    logits = model(**enc).logits
                probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
                for row in probs:
                    scores.append(
                        (
                            round(float(row[ent_idx]), 4),
                            round(float(row[neu_idx]), 4),
                            round(float(row[con_idx]), 4),
                        )
                    )
        return scores

    def _predict_b0(
        self, contexts: list[str], prompts: list[str], responses: list[str], model_id: str = "b0_tfidf_svm"
    ) -> np.ndarray:
        pipe = self._load_joblib_artifact(model_id)
        texts = [f"CTX: {c} \nPRM: {p} \nRSP: {r}" for c, p, r in zip(contexts, prompts, responses)]
        raw_probs = pipe.predict_proba(texts)
        classes = [str(c).lower() for c in pipe.named_steps["clf"].classes_]
        order = [classes.index(lbl) for lbl in LABELS]
        return np.asarray(raw_probs[:, order], dtype=np.float64)

    def _predict_encoder(
        self,
        encoder_id: str,
        contexts: list[str],
        prompts: list[str],
        responses: list[str],
        *,
        device: str,
    ) -> np.ndarray:
        import torch

        model, tokenizer, max_len, min_ctx = self._ensure_encoder_loaded(encoder_id, device)
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        encoded_items = [
            smart_truncate_pair(
                tokenizer,
                c,
                p,
                r,
                max_length=max_len,
                min_context_tokens=min_ctx,
            )
            for c, p, r in zip(contexts, prompts, responses)
        ]

        batch_size = max(1, self.cfg.gpu_batch_size if device == "cuda" else 8)
        all_probs: list[np.ndarray] = []

        # Map id2label to canonical [no, intrinsic, extrinsic] order
        id2label = getattr(model.config, "id2label", {}) or {}
        label_to_col = {str(v).strip().lower(): int(k) for k, v in id2label.items()}
        col_order = [label_to_col.get(lbl, idx) for idx, lbl in enumerate(LABELS)]

        with torch.inference_mode():
            for start in range(0, len(encoded_items), batch_size):
                chunk = encoded_items[start : start + batch_size]
                chunk_max = max(len(x["input_ids"]) for x in chunk)
                input_ids = [x["input_ids"] + [pad_id] * (chunk_max - len(x["input_ids"])) for x in chunk]
                attn = [x["attention_mask"] + [0] * (chunk_max - len(x["attention_mask"])) for x in chunk]

                ids_t = torch.tensor(input_ids, dtype=torch.long, device=device)
                attn_t = torch.tensor(attn, dtype=torch.long, device=device)
                if device == "cuda":
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        logits = model(input_ids=ids_t, attention_mask=attn_t).logits
                else:
                    logits = model(input_ids=ids_t, attention_mask=attn_t).logits

                probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
                all_probs.append(probs[:, col_order])

        return np.vstack(all_probs) if all_probs else np.zeros((0, 3), dtype=np.float64)

    def _predict_b2(
        self,
        contexts: list[str],
        prompts: list[str],
        responses: list[str],
        sym_list: list[dict[str, Any]],
        sim_nli_list: list[dict[str, float]],
        *,
        device: str,
        model_id: str = "b2_evidence",
    ) -> np.ndarray:
        bundle = self._load_joblib_artifact(model_id)
        base_b1_id = Path(str(bundle.get("base_b1_dir", "outputs/models/b1_xlmr"))).name
        b1_probs = self._predict_encoder(base_b1_id, contexts, prompts, responses, device=device)

        feature_columns: list[str] = list(bundle["feature_columns"])
        rows: list[list[float]] = []
        for idx in range(len(contexts)):
            sym = sym_list[idx]
            feat_map: dict[str, float] = {
                "b1_prob_no": float(b1_probs[idx, 0]),
                "b1_prob_intrinsic": float(b1_probs[idx, 1]),
                "b1_prob_extrinsic": float(b1_probs[idx, 2]),
                **sim_nli_list[idx],
                "numeric_mismatch": float(sym["numeric_mismatch"]),
                "date_mismatch": float(sym["date_mismatch"]),
                "currency_mismatch": float(sym["currency_mismatch"]),
                "negation_flip": float(sym["negation_flip"]),
                "unmatched_entity_count": float(sym["unmatched_entity_count"]),
                "number_overlap_ratio": float(sym["number_overlap_ratio"]),
                "symbolic_conflict_count": float(sym["symbolic_conflict_count"]),
            }
            rows.append([feat_map.get(col, 0.0) for col in feature_columns])

        X = np.asarray(rows, dtype=np.float32)
        raw_probs = bundle["meta_classifier"].predict_proba(X)
        temperature = float(bundle.get("temperature", 1.0))
        return apply_temperature_scaling(raw_probs, temperature)

    def _ensure_v2_loaded(self, device: str) -> tuple[dict[str, Any], Any, Any, Any, Any]:
        paths = self._resolve_v2_paths()
        if paths is None:
            raise FileNotFoundError("V2 Commercial artifacts not found in outputs/models_v2/.")
        bundle_path, dir_a, dir_b = paths

        if self._v2_bundle is None:
            self._v2_bundle = joblib.load(bundle_path)

        if self._v2_model_a is not None and self._v2_model_b is not None and self._v2_device == device:
            return self._v2_bundle, self._v2_model_a, self._v2_tok_a, self._v2_model_b, self._v2_tok_b

        # Free V1 GPU encoder first to stay comfortably inside 4GB VRAM
        if self._gpu_model is not None:
            self._release_gpu_model()
        self._release_v2_models()

        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        bf16_ok = device == "cuda" and torch.cuda.is_available() and torch.cuda.is_bf16_supported()

        tok_a = AutoTokenizer.from_pretrained(str(dir_a), local_files_only=True)
        mod_a = AutoModelForSequenceClassification.from_pretrained(str(dir_a), local_files_only=True).eval()
        if device == "cuda":
            mod_a = mod_a.to(dtype=torch.bfloat16 if bf16_ok else torch.float32, device="cuda")

        tok_b = AutoTokenizer.from_pretrained(str(dir_b), local_files_only=True)
        mod_b = AutoModelForSequenceClassification.from_pretrained(str(dir_b), local_files_only=True).eval()
        if device == "cuda":
            mod_b = mod_b.to(dtype=torch.float16, device="cuda")

        self._v2_model_a = mod_a
        self._v2_tok_a = tok_a
        self._v2_model_b = mod_b
        self._v2_tok_b = tok_b
        self._v2_device = device
        return self._v2_bundle, mod_a, tok_a, mod_b, tok_b

    def _run_hf_logits(
        self,
        model: Any,
        tokenizer: Any,
        contexts: list[str],
        prompts: list[str],
        responses: list[str],
        *,
        device: str,
        use_bf16: bool = False,
        use_fp16: bool = False,
    ) -> np.ndarray:
        import torch

        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        encoded_items = [
            smart_truncate_pair(tokenizer, c, p, r, max_length=512, min_context_tokens=220)
            for c, p, r in zip(contexts, prompts, responses)
        ]
        batch_size = max(1, self.cfg.gpu_batch_size if device == "cuda" else 8)
        id2label = getattr(model.config, "id2label", {}) or {}
        label_to_col = {str(v).strip().lower(): int(k) for k, v in id2label.items()}
        col_order = [label_to_col.get(lbl, idx) for idx, lbl in enumerate(LABELS)]

        chunks: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(encoded_items), batch_size):
                chunk = encoded_items[start : start + batch_size]
                chunk_max = max(len(x["input_ids"]) for x in chunk)
                input_ids = [x["input_ids"] + [pad_id] * (chunk_max - len(x["input_ids"])) for x in chunk]
                attn = [x["attention_mask"] + [0] * (chunk_max - len(x["attention_mask"])) for x in chunk]
                ids_t = torch.tensor(input_ids, dtype=torch.long, device=device)
                attn_t = torch.tensor(attn, dtype=torch.long, device=device)
                if device == "cuda" and (use_bf16 or use_fp16):
                    dt = torch.bfloat16 if use_bf16 else torch.float16
                    with torch.amp.autocast("cuda", dtype=dt):
                        logits = model(input_ids=ids_t, attention_mask=attn_t).logits
                else:
                    logits = model(input_ids=ids_t, attention_mask=attn_t).logits
                chunks.append(logits.float().cpu().numpy()[:, col_order])
        return np.vstack(chunks) if chunks else np.zeros((0, 3), dtype=np.float32)

    @staticmethod
    def _lcs_len_bounded(a: list[str], b: list[str]) -> int:
        if not a or not b:
            return 0
        a = a[:120]
        b = b[:240]
        prev = [0] * (len(b) + 1)
        for ta in a:
            curr = [0] * (len(b) + 1)
            for j, tb in enumerate(b, start=1):
                curr[j] = prev[j - 1] + 1 if ta == tb else (prev[j] if prev[j] >= curr[j - 1] else curr[j - 1])
            prev = curr
        return prev[-1]

    def _predict_v2_commercial(
        self,
        contexts: list[str],
        prompts: list[str],
        responses: list[str],
        sym_list: list[dict[str, Any]],
        all_claims: list[list[dict[str, Any]]],
        *,
        device: str,
    ) -> np.ndarray:
        import torch

        bundle, mod_a, tok_a, mod_b, tok_b = self._ensure_v2_loaded(device)
        bf16_ok = device == "cuda" and torch.cuda.is_available() and torch.cuda.is_bf16_supported()

        logits_a = self._run_hf_logits(mod_a, tok_a, contexts, prompts, responses, device=device, use_bf16=bf16_ok, use_fp16=False)
        logits_b = self._run_hf_logits(mod_b, tok_b, contexts, prompts, responses, device=device, use_bf16=False, use_fp16=(device == "cuda"))

        def _softmax_np(lg: np.ndarray) -> np.ndarray:
            shifted = lg - np.max(lg, axis=1, keepdims=True)
            ex = np.exp(shifted)
            return ex / np.clip(np.sum(ex, axis=1, keepdims=True), 1e-12, None)

        pa = _softmax_np(logits_a)
        pb = _softmax_np(logits_b)

        # Optional CPU E5 embedder for sentence cosine similarity (0 MB VRAM)
        if self._v2_embedder is None and not self._v2_embedder_unavailable:
            try:
                from sentence_transformers import SentenceTransformer

                self._v2_embedder = SentenceTransformer(
                    "intfloat/multilingual-e5-small", device="cpu", local_files_only=True
                )
            except Exception:
                self._v2_embedder_unavailable = True

        # Batch E5 similarity for all claims on CPU
        e5_pairs: list[tuple[str, str]] = []
        e5_owners: list[int] = []
        for idx, claims in enumerate(all_claims):
            for c in claims:
                ev = str(c.get("evidence") or "").strip() or contexts[idx][:400]
                cl = str(c.get("claim") or "").strip()
                if ev and cl:
                    e5_pairs.append((ev, cl))
                    e5_owners.append(idx)

        min_cos_arr = np.full(len(contexts), 0.5, dtype=np.float32)
        mean_cos_arr = np.full(len(contexts), 0.5, dtype=np.float32)
        if e5_pairs and self._v2_embedder is not None:
            emb_p = self._v2_embedder.encode([f"passage: {p}" for p, _ in e5_pairs], batch_size=32, normalize_embeddings=True, show_progress_bar=False)
            emb_h = self._v2_embedder.encode([f"query: {h}" for _, h in e5_pairs], batch_size=32, normalize_embeddings=True, show_progress_bar=False)
            sims = np.sum(emb_p * emb_h, axis=1)
            by_owner: dict[int, list[float]] = {}
            for j, sv in enumerate(sims):
                by_owner.setdefault(e5_owners[j], []).append(float(sv))
            for owner, vals in by_owner.items():
                min_cos_arr[owner] = min(vals)
                mean_cos_arr[owner] = float(np.mean(vals))

        feat_cols: list[str] = list(bundle["feature_columns"])
        rows: list[list[float]] = []
        for idx in range(len(contexts)):
            p_a = np.clip(pa[idx], 1e-6, 1.0 - 1e-6)
            p_b = np.clip(pb[idx], 1e-6, 1.0 - 1e-6)
            lo_a = np.log(p_a / (1.0 - p_a))
            lo_b = np.log(p_b / (1.0 - p_b))
            ent_a = float(-np.sum(p_a * np.log(p_a)))
            ent_b = float(-np.sum(p_b * np.log(p_b)))
            sa = np.sort(pa[idx])
            sb = np.sort(pb[idx])
            m_ab = 0.5 * (pa[idx] + pb[idx])
            js_ab = float(
                0.5 * np.sum(np.clip(pa[idx], 1e-7, 1.0) * np.log(np.clip(pa[idx], 1e-7, 1.0) / np.clip(m_ab, 1e-7, 1.0)))
                + 0.5 * np.sum(np.clip(pb[idx], 1e-7, 1.0) * np.log(np.clip(pb[idx], 1e-7, 1.0) / np.clip(m_ab, 1e-7, 1.0)))
            )
            l1_ab = float(np.sum(np.abs(pa[idx] - pb[idx])))

            claims = all_claims[idx]
            sym = sym_list[idx]
            ctx = contexts[idx]
            rsp = responses[idx]
            mismatch_cnt = sum(len(c.get("mismatch_numbers") or []) for c in claims)
            ctx_toks = _tokenize_words(ctx)
            rsp_toks = _tokenize_words(rsp)
            ctx_content = {t for t in ctx_toks if t not in _VN_STOPWORDS}
            rsp_content = [t for t in rsp_toks if t not in _VN_STOPWORDS]
            novel_content_ratio = sum(1 for t in rsp_content if t not in ctx_content) / max(1, len(rsp_content))
            novel_ent_ratio = len(sym.get("unmatched_entities") or []) / max(1, len(rsp_content))
            num_novel_ratio = max(0.0, 1.0 - float(sym.get("number_overlap_ratio", 1.0)))
            len_ratio = len(rsp_toks) / max(1, len(ctx_toks))
            rouge_l_prec = self._lcs_len_bounded(rsp_toks, ctx_toks) / max(1, len(rsp_toks))

            cons = [float(c["nli_contradiction"]) for c in claims if c.get("nli_contradiction") is not None]
            ents = [float(c["nli_entailment"]) for c in claims if c.get("nli_entailment") is not None]

            fmap: dict[str, float] = {
                "ba_p_no": float(pa[idx, 0]),
                "ba_p_int": float(pa[idx, 1]),
                "ba_p_ext": float(pa[idx, 2]),
                "ba_lo_no": float(lo_a[0]),
                "ba_lo_int": float(lo_a[1]),
                "ba_lo_ext": float(lo_a[2]),
                "ba_entropy": ent_a,
                "ba_margin": float(sa[-1] - sa[-2]),
                "bb_p_no": float(pb[idx, 0]),
                "bb_p_int": float(pb[idx, 1]),
                "bb_p_ext": float(pb[idx, 2]),
                "bb_lo_no": float(lo_b[0]),
                "bb_lo_int": float(lo_b[1]),
                "bb_lo_ext": float(lo_b[2]),
                "bb_entropy": ent_b,
                "bb_margin": float(sb[-1] - sb[-2]),
                "js_div_ab": js_ab,
                "l1_diff_ab": l1_ab,
                "num_mismatch_count": float(mismatch_cnt),
                "num_novel_ratio": float(num_novel_ratio),
                "percent_mismatch": float(bool(sym.get("numeric_mismatch")) and ("%" in rsp or "phần trăm" in rsp.lower())),
                "year_date_mismatch": float(bool(sym.get("date_mismatch"))),
                "negation_polarity_flip": float(bool(sym.get("negation_flip"))),
                "novel_entity_ratio": float(novel_ent_ratio),
                "novel_content_token_ratio": float(novel_content_ratio),
                "length_ratio": float(len_ratio),
                "rouge_l_precision": float(rouge_l_prec),
                "claim_max_contradiction": max(cons) if cons else 0.0,
                "claim_mean_contradiction": float(np.mean(cons)) if cons else 0.0,
                "claim_min_entailment": min(ents) if ents else 0.5,
                "claim_min_cosine_sim": float(min_cos_arr[idx]),
                "claim_mean_cosine_sim": float(mean_cos_arr[idx]),
            }
            rows.append([fmap.get(col, 0.0) for col in feat_cols])

        X = np.asarray(rows, dtype=np.float32)
        meta_name = str(bundle.get("best_meta_name", "M3_lightgbm"))
        w_a = float(bundle.get("weight_a", 0.5))
        m1_lg = w_a * logits_a + (1.0 - w_a) * logits_b
        if meta_name == "M1_weighted_blend":
            raw_lg = m1_lg
        elif meta_name == "M2_logreg":
            X_sc = bundle["scaler"].transform(X)
            raw_lg = np.log(np.clip(bundle["m2_logreg"].predict_proba(X_sc), 1e-7, 1.0))
        elif meta_name == "M3_lightgbm":
            raw_lg = np.log(np.clip(bundle["m3_lightgbm"].predict_proba(X), 1e-7, 1.0))
        else:
            m3_lg = np.log(np.clip(bundle["m3_lightgbm"].predict_proba(X), 1e-7, 1.0))
            alpha = float(bundle.get("alpha_m1", 0.5))
            raw_lg = alpha * m1_lg + (1.0 - alpha) * m3_lg

        temp = float(bundle.get("temperature", 1.0))
        probs = _softmax_np(raw_lg / max(0.05, temp))
        if bundle.get("multipliers_applied") and bundle.get("class_multipliers"):
            mult = np.asarray(bundle["class_multipliers"], dtype=np.float64).reshape(1, 3)
            probs = probs * mult
            probs = probs / np.clip(probs.sum(axis=1, keepdims=True), 1e-12, None)
        return np.asarray(probs, dtype=np.float64)

    def _run_with_fallback(
        self,
        requested_model: str,
        contexts: list[str],
        prompts: list[str],
        responses: list[str],
        sym_list: list[dict[str, Any]],
        sim_nli_list: list[dict[str, float]],
        all_claims: list[list[dict[str, Any]]] | None = None,
    ) -> tuple[str, str, np.ndarray, dict[str, Any] | None]:
        """Run inference with explicit VRAM protection & fallback chain."""
        target_device = self._resolve_device()

        if requested_model == "b0_tfidf_svm":
            probs = self._predict_b0(contexts, prompts, responses, model_id="b0_tfidf_svm")
            return "b0_tfidf_svm", "cpu", probs, None

        if requested_model == "v2_commercial":
            try:
                probs = self._predict_v2_commercial(
                    contexts, prompts, responses, sym_list, all_claims or [[] for _ in contexts], device=target_device
                )
                return "v2_commercial", target_device, probs, None
            except Exception as exc:
                reason = f"{type(exc).__name__}: {exc}"
                logger.warning("v2_commercial failed (%s); clearing VRAM and falling back to b2_evidence.", reason)
                self._release_gpu_model()
                fb_device = "cpu" if _is_gpu_error(exc) else target_device
                try:
                    probs = self._predict_b2(
                        contexts, prompts, responses, sym_list, sim_nli_list, device=fb_device
                    )
                    return (
                        "b2_evidence",
                        fb_device,
                        probs,
                        {"from": "v2_commercial", "to": "b2_evidence", "reason": reason},
                    )
                except Exception as exc2:
                    self._release_gpu_model()
                    probs = self._predict_b0(contexts, prompts, responses)
                    return (
                        "b0_tfidf_svm",
                        "cpu",
                        probs,
                        {"from": "v2_commercial", "to": "b0_tfidf_svm", "reason": f"{reason} | {exc2}"},
                    )

        if requested_model == "b2_evidence":
            try:
                probs = self._predict_b2(
                    contexts, prompts, responses, sym_list, sim_nli_list, device=target_device
                )
                return "b2_evidence", target_device, probs, None
            except Exception as exc:
                reason = f"{type(exc).__name__}: {exc}"
                logger.warning("b2_evidence failed (%s); clearing VRAM and falling back.", reason)
                self._release_gpu_model()

                # Fallback 1: b1_xlmr (use CPU if GPU caused the error, otherwise target_device)
                fb_device = "cpu" if _is_gpu_error(exc) else target_device
                try:
                    probs = self._predict_encoder("b1_xlmr", contexts, prompts, responses, device=fb_device)
                    return (
                        "b1_xlmr",
                        fb_device,
                        probs,
                        {"from": "b2_evidence", "to": "b1_xlmr", "reason": reason},
                    )
                except Exception as exc2:
                    self._release_gpu_model()
                    reason2 = f"{reason} | b1_xlmr: {type(exc2).__name__}: {exc2}"
                    logger.warning("b1_xlmr fallback failed (%s); falling back to b0_tfidf_svm.", reason2)
                    probs = self._predict_b0(contexts, prompts, responses)
                    return (
                        "b0_tfidf_svm",
                        "cpu",
                        probs,
                        {"from": "b2_evidence", "to": "b0_tfidf_svm", "reason": reason2},
                    )

        # b1_xlmr or other HF encoder
        try:
            probs = self._predict_encoder(requested_model, contexts, prompts, responses, device=target_device)
            return requested_model, target_device, probs, None
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
            logger.warning("%s failed (%s); clearing VRAM and falling back to b0_tfidf_svm.", requested_model, reason)
            self._release_gpu_model()
            probs = self._predict_b0(contexts, prompts, responses)
            return (
                "b0_tfidf_svm",
                "cpu",
                probs,
                {"from": requested_model, "to": "b0_tfidf_svm", "reason": reason},
            )

    def verify_batch(
        self,
        items: Sequence[dict[str, str]],
        *,
        model_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Verify a batch of `{context, prompt, response}` items."""
        if not items:
            return []

        t0 = time.perf_counter()
        requested = (model_id or self.cfg.default_model).strip()
        avail = set(self.available_models())
        if requested not in avail:
            if "v2_commercial" in avail:
                requested = "v2_commercial"
            elif self.cfg.default_model in avail:
                requested = self.cfg.default_model
            elif "b0_tfidf_svm" in avail:
                requested = "b0_tfidf_svm"
            else:
                raise RuntimeError(f"Model '{requested}' not found in {self.models_dir} (available: {sorted(avail)})")

        contexts = [str(it.get("context") or "").strip() for it in items]
        prompts = [str(it.get("prompt") or "").strip() for it in items]
        responses = [str(it.get("response") or "").strip() for it in items]

        rt = dict(self.runtime_settings)
        high_thr = float(rt.get("auto_decision_threshold", self.cfg.high_conf_threshold))
        low_thr = min(float(self.cfg.low_conf_threshold), max(0.35, round(high_thr - 0.20, 2)))
        use_guardrails = bool(rt.get("enable_guardrails", True))
        use_long_doc = bool(rt.get("enable_long_doc_retrieval", True))
        long_doc_thr = int(rt.get("long_doc_word_threshold", 220))

        # Long-document evidence retrieval (controlled dynamically by runtime settings)
        focused_contexts: list[str] = []
        ctx_word_counts: list[int] = []
        long_doc_flags: list[bool] = []
        for c, p, r in zip(contexts, prompts, responses):
            if use_long_doc:
                f_ctx, wc, used_long = build_focused_context(c, r, p, word_threshold=long_doc_thr)
            else:
                f_ctx = c
                wc = len(c.split()) if c else 0
                used_long = False
            focused_contexts.append(f_ctx)
            ctx_word_counts.append(wc)
            long_doc_flags.append(used_long)

        # Use focused context for model features when long-doc retrieval was triggered
        sym_list = [extract_symbolic_signals(fc, r) for fc, r in zip(focused_contexts, responses)]
        sim_nli_list = [
            extract_similarity_and_nli_features(fc, p, r, s)
            for fc, p, r, s in zip(focused_contexts, prompts, responses, sym_list)
        ]

        # Extract claim-evidence alignments on full context
        all_claims: list[list[dict[str, Any]]] = [
            extract_claim_evidence_alignment(c, r, max_claims=12)
            for c, r in zip(contexts, responses)
        ]

        with self._lock:
            target_dev = self._resolve_device()

            # Batch claim-level NLI scoring BEFORE B2 so B2 receives real mDeBERTa NLI features
            if requested != "b0_tfidf_svm":
                nli_pairs: list[tuple[str, str]] = []
                nli_locs: list[tuple[int, int]] = []
                for item_idx, claims_list in enumerate(all_claims):
                    for claim_idx, claim_item in enumerate(claims_list):
                        premise = str(claim_item.get("_nli_premise") or claim_item.get("evidence") or "").strip()
                        hyp = str(claim_item.get("claim") or "").strip()
                        if premise and hyp:
                            nli_pairs.append((premise, hyp))
                            nli_locs.append((item_idx, claim_idx))
                if nli_pairs:
                    try:
                        nli_scores = self._score_claim_nli_batch(nli_pairs, device=target_dev)
                        per_item_ent: dict[int, list[float]] = {}
                        per_item_neu: dict[int, list[float]] = {}
                        per_item_con: dict[int, list[float]] = {}
                        for (item_idx, claim_idx), (ent_s, neu_s, con_s) in zip(nli_locs, nli_scores):
                            claim_item = all_claims[item_idx][claim_idx]
                            claim_item["nli_entailment"] = ent_s
                            claim_item["nli_contradiction"] = con_s
                            if (
                                con_s >= self.nli_claim_conflict_threshold
                                and float(claim_item.get("overlap_score", 0.0)) >= 0.25
                            ):
                                claim_item["alignment"] = "conflict"
                                claim_item["conflict_reason"] = "semantic_contradiction"
                            per_item_ent.setdefault(item_idx, []).append(ent_s)
                            per_item_neu.setdefault(item_idx, []).append(neu_s)
                            per_item_con.setdefault(item_idx, []).append(con_s)

                        for item_idx in per_item_ent:
                            ents = per_item_ent[item_idx]
                            neus = per_item_neu[item_idx]
                            cons = per_item_con[item_idx]
                            sim_nli_list[item_idx]["nli_entailment_max"] = round(max(ents), 4)
                            sim_nli_list[item_idx]["nli_entailment_min"] = round(min(ents), 4)
                            sim_nli_list[item_idx]["nli_contradiction_max"] = round(max(cons), 4)
                            sim_nli_list[item_idx]["nli_contradiction_mean"] = round(sum(cons) / len(cons), 4)
                            sim_nli_list[item_idx]["nli_neutral_max"] = round(max(neus), 4)
                    except Exception as exc:
                        logger.warning("Claim-level NLI scoring skipped (%s: %s).", type(exc).__name__, exc)

            used_model, used_device, probs_mat, fallback_info = self._run_with_fallback(
                requested, focused_contexts, prompts, responses, sym_list, sim_nli_list, all_claims=all_claims
            )

        total_ms = (time.perf_counter() - t0) * 1000.0
        per_item_ms = round(total_ms / max(1, len(items)), 2)

        results: list[dict[str, Any]] = []
        for idx in range(len(items)):
            probs_dict = _normalize_probs(probs_mat[idx])
            best_label = max(LABELS, key=lambda k: probs_dict[k])
            claims_alignment = all_claims[idx]
            for c_item in claims_alignment:
                c_item.pop("_nli_premise", None)

            if use_guardrails:
                (
                    best_label,
                    confidence,
                    probs_dict,
                    decision,
                    decision_reason,
                    override_signals,
                ) = apply_numeric_conflict_guardrail(
                    label=best_label,
                    probs=probs_dict,
                    claims=claims_alignment,
                    high_threshold=high_thr,
                    low_threshold=low_thr,
                )

                # Semantic conflict guardrail (non-numeric contradictions) when not already overridden
                if not override_signals:
                    (
                        best_label,
                        confidence,
                        probs_dict,
                        decision,
                        decision_reason,
                        sem_override_signals,
                    ) = apply_semantic_conflict_guardrail(
                        label=best_label,
                        probs=probs_dict,
                        claims=claims_alignment,
                        high_threshold=high_thr,
                        low_threshold=low_thr,
                        contradiction_threshold=self.nli_override_contradiction_threshold,
                        entailment_max=self.nli_override_entailment_max,
                    )
                    if sem_override_signals:
                        override_signals = sem_override_signals
            else:
                confidence = float(probs_dict.get(best_label, max(probs_dict.values())))
                decision, decision_reason = decide_selective_prediction(
                    confidence,
                    high_threshold=high_thr,
                    low_threshold=low_thr,
                )
                override_signals = {}

            sym = sym_list[idx]
            sn = sim_nli_list[idx]
            evidence_signals = _build_evidence_signals(
                context=contexts[idx],
                response=responses[idx],
                claims=claims_alignment,
                sym=sym,
                sn=sn,
                used_model=used_model,
            )
            signals: dict[str, Any] = {
                "device": used_device,
                "context_word_count": ctx_word_counts[idx],
                "long_doc_retrieval_used": long_doc_flags[idx],
                "numeric_mismatch": sym["numeric_mismatch"],
                "date_mismatch": sym["date_mismatch"],
                "currency_mismatch": sym["currency_mismatch"],
                "negation_flip": sym["negation_flip"],
                "unmatched_entities": sym["unmatched_entities"],
                "semantic_similarity": sn["semantic_similarity"],
                "unigram_coverage": sn["unigram_coverage"],
                "novel_token_ratio": sn["novel_token_ratio"],
                "nli_entailment_max": sn["nli_entailment_max"],
                "nli_contradiction_max": sn["nli_contradiction_max"],
                "nli_neutral_max": sn["nli_neutral_max"],
                "evidence_signals": evidence_signals,
            }
            if override_signals:
                signals.update(override_signals)
            if fallback_info is not None:
                signals["fallback"] = fallback_info

            results.append(
                {
                    "model_id": used_model,
                    "label": best_label,
                    "confidence": confidence,
                    "decision": decision,
                    "decision_reason": decision_reason,
                    "probs": probs_dict,
                    "signals": signals,
                    "claims": claims_alignment,
                    "elapsed_ms": per_item_ms,
                }
            )
        return results

    def verify(
        self,
        context: str,
        prompt: str,
        response: str,
        *,
        model_id: str | None = None,
    ) -> dict[str, Any]:
        """Verify a single `(context, prompt, response)` triplet."""
        return self.verify_batch(
            [{"context": context, "prompt": prompt, "response": response}],
            model_id=model_id,
        )[0]

    def health(self) -> dict[str, Any]:
        cuda_available = False
        gpu_name: str | None = None
        vram_allocated_mb: float | None = None
        vram_total_mb: float | None = None
        try:
            import torch

            cuda_available = bool(torch.cuda.is_available())
            if cuda_available:
                gpu_name = torch.cuda.get_device_name(0)
                vram_allocated_mb = round(torch.cuda.memory_allocated(0) / (1024 * 1024), 1)
                vram_total_mb = round(
                    torch.cuda.get_device_properties(0).total_memory / (1024 * 1024), 1
                )
        except Exception:
            pass

        return {
            "default_model": self.cfg.default_model,
            "configured_device": self.cfg.device,
            "cuda_available": cuda_available,
            "gpu_name": gpu_name,
            "vram_allocated_mb": vram_allocated_mb,
            "vram_total_mb": vram_total_mb,
            "active_gpu_model": self._gpu_model_id,
            "available_models": self.available_models(),
        }
