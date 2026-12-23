"""Fast Symbolic Extractor (< 2 ms per claim) for Vietnamese Hallucination Signals.

Uses pre-compiled regexes and an in-memory Aho-Corasick automaton to normalize and verify:
- Currencies (`1.500.000đ` == `1,5 triệu` == `1.5tr` == `1.500.000 VNĐ`, USD/EUR)
- Dates (`15/03/2026` == `ngày 15 tháng 3 năm 2026` == `2026-03-15`)
- Percentages & numeric values (`12.5%` == `12,5%`, plain counts/durations)
- Negation & limitation polarity flips (`không`, `chưa`, `miễn`, `ngoại trừ`, `bãi bỏ`,
  `tối đa` vs `tối thiểu`, `miễn phí` vs `thu phí`)
- Unmatched proper entities / acronyms / SKU & legal codes

Returns `SymbolicSignals` from `contracts/schemas.py`.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import re
import time
from typing import Sequence
import unicodedata

from contracts.schemas import SymbolicSignals

# ---------------------------------------------------------------------------
# Pure-Python Aho-Corasick Automaton (single O(n) pass, < 0.05 ms, CPU-only)
# ---------------------------------------------------------------------------


class _ACNode:
    __slots__ = ("children", "fail", "outputs")

    def __init__(self) -> None:
        self.children: dict[str, _ACNode] = {}
        self.fail: _ACNode | None = None
        self.outputs: list[tuple[str, str]] = []  # (pattern, category)


class AhoCorasickMatcher:
    """Multi-pattern matcher with word-boundary validation for Vietnamese cues."""

    def __init__(self, patterns: Sequence[tuple[str, str]]) -> None:
        self._root = _ACNode()
        for phrase, category in patterns:
            node = self._root
            for ch in phrase:
                nxt = node.children.get(ch)
                if nxt is None:
                    nxt = _ACNode()
                    node.children[ch] = nxt
                node = nxt
            node.outputs.append((phrase, category))
        self._build_failure_links()

    def _build_failure_links(self) -> None:
        queue: deque[_ACNode] = deque()
        for child in self._root.children.values():
            child.fail = self._root
            queue.append(child)

        while queue:
            current = queue.popleft()
            for ch, nxt in current.children.items():
                fail_node = current.fail
                while fail_node is not None and ch not in fail_node.children:
                    fail_node = fail_node.fail
                nxt.fail = fail_node.children[ch] if fail_node is not None else self._root
                nxt.outputs.extend(nxt.fail.outputs)
                queue.append(nxt)

    def find_categories(self, lowered_text: str) -> dict[str, set[str]]:
        """Return `{category: {matched_phrases}}` ensuring token boundaries."""
        results: dict[str, set[str]] = {}
        root = self._root
        node = root
        n = len(lowered_text)

        for idx, ch in enumerate(lowered_text):
            while node is not root and ch not in node.children:
                node = node.fail or root
            nxt = node.children.get(ch)
            node = nxt if nxt is not None else root
            if node.outputs:
                if idx + 1 < n and lowered_text[idx + 1].isalnum():
                    continue
                for phrase, category in node.outputs:
                    start = idx - len(phrase) + 1
                    if start <= 0 or not lowered_text[start - 1].isalnum():
                        bucket = results.get(category)
                        if bucket is None:
                            results[category] = {phrase}
                        else:
                            bucket.add(phrase)
        return results


_CUE_PATTERNS: tuple[tuple[str, str], ...] = (
    # Negation / exemption / prohibition / repeal
    ("không", "NEGATION"),
    ("chưa", "NEGATION"),
    ("chẳng", "NEGATION"),
    ("không phải", "NEGATION"),
    ("không được", "NEGATION"),
    ("không áp dụng", "NEGATION"),
    ("không bao gồm", "NEGATION"),
    ("không hỗ trợ", "NEGATION"),
    ("không có", "NEGATION"),
    ("không thu phí", "FREE"),
    ("miễn", "NEGATION"),
    ("miễn phí", "FREE"),
    ("miễn trừ", "NEGATION"),
    ("ngoại trừ", "NEGATION"),
    ("trừ trường hợp", "NEGATION"),
    ("bãi bỏ", "NEGATION"),
    ("chấm dứt", "NEGATION"),
    ("hủy bỏ", "NEGATION"),
    ("cấm", "NEGATION"),
    ("nghiêm cấm", "NEGATION"),
    ("từ chối", "NEGATION"),
    ("vô hiệu", "NEGATION"),
    # Paid / fee cues (contrasts with FREE)
    ("thu phí", "PAID"),
    ("có phí", "PAID"),
    ("tính phí", "PAID"),
    # Upper-bound limitation cues
    ("tối đa", "UPPER_BOUND"),
    ("nhiều nhất", "UPPER_BOUND"),
    ("không quá", "UPPER_BOUND"),
    ("không vượt quá", "UPPER_BOUND"),
    # Lower-bound limitation cues
    ("tối thiểu", "LOWER_BOUND"),
    ("ít nhất", "LOWER_BOUND"),
    ("không dưới", "LOWER_BOUND"),
)

_AC_MATCHER = AhoCorasickMatcher(_CUE_PATTERNS)

# ---------------------------------------------------------------------------
# Pre-compiled Regexes for Currency, Date, Percentage, Numbers, and Entities
# ---------------------------------------------------------------------------

_VND_MULTIPLIER_MAP: dict[str, float] = {
    "tỷ": 1_000_000_000.0,
    "tỉ": 1_000_000_000.0,
    "triệu": 1_000_000.0,
    "tr": 1_000_000.0,
    "nghìn": 1_000.0,
    "ngàn": 1_000.0,
    "k": 1_000.0,
}

_THOUSAND_DOT_RE = re.compile(r"^\d{1,3}(?:\.\d{3})+$")
_THOUSAND_COMMA_RE = re.compile(r"^\d{1,3}(?:,\d{3})+$")
_HAS_DIGIT_RE = re.compile(r"\d")

# 1.5tr, 1,5 triệu, 2 tỷ đồng, 500k, 500 nghìn đồng
_CURRENCY_MULT_RE = re.compile(
    r"\b(\d+(?:[.,]\d+)*)\s*(tỷ|tỉ|triệu|tr|nghìn|ngàn|k)\b(?:\s*(?:đồng|vnđ|vnd|đ|₫))?"
)

# 1.500.000đ, 1.500.000 VNĐ, 2,000,000 đồng, 500000 vnd
_CURRENCY_VND_RE = re.compile(
    r"\b(\d+(?:[.,]\d+)*)\s*(?:đồng|vnđ|vnd|đ|₫)(?!\w)"
)

# $100, €50, 100 usd, 50 eur
_CURRENCY_FX_RE = re.compile(
    r"(?:(\$|€)\s*(\d+(?:[.,]\d+)*)|\b(\d+(?:[.,]\d+)*)\s*(usd|eur)\b)"
)

# Dates
_DATE_VN_FULL_RE = re.compile(r"(?:ngày\s+)?(\d{1,2})\s+tháng\s+(\d{1,2})\s+năm\s+((?:19|20)\d{2})\b")
_DATE_VN_DM_RE = re.compile(r"ngày\s+(\d{1,2})\s+tháng\s+(\d{1,2})\b(?!\s+năm)")
_DATE_VN_MY_RE = re.compile(r"tháng\s+(\d{1,2})\s*(?:năm|/|-)\s*((?:19|20)\d{2})\b")
_DATE_ISO_RE = re.compile(r"\b((?:19|20)\d{2})-(\d{1,2})-(\d{1,2})\b")
_DATE_DMY_RE = re.compile(r"\b(\d{1,2})[/.-](\d{1,2})[/.-]((?:19|20)\d{2})\b(?!/)")
_DATE_YEAR_RE = re.compile(r"\bnăm\s+((?:19|20)\d{2})\b")

# Legal decree codes (excluded from plain dates/numbers)
_LEGAL_DECREE_RE = re.compile(r"\b\d+/\d{4}/[a-zà-ỹđ]+(?:-[a-zà-ỹđ]+)*\b")

# Percentages: 12.5%, 12,5%, 12.5 phần trăm
_PERCENT_RE = re.compile(r"\b(\d+(?:[.,]\d+)?)\s*(?:%|phần\s+trăm\b)")

# Plain numbers
_PLAIN_NUM_RE = re.compile(r"\b(\d+(?:[.,]\d+)*)\b")

# Word tokens for overlap checks
_CONTENT_WORD_RE = re.compile(r"[a-zà-ỹđ0-9]{2,}")

# Fast token scan for entities (avoids expensive Unicode character-class backtracking)
_ENTITY_TOKEN_RE = re.compile(r"[^\s,;:.!?()\"'“”\[\]]+")

_ENTITY_STOPWORDS: frozenset[str] = frozenset(
    {
        "theo",
        "tuy",
        "nhiên",
        "ngoài",
        "ra",
        "đơn",
        "vị",
        "này",
        "ngân",
        "hàng",
        "công",
        "ty",
        "quy",
        "định",
        "điều",
        "khoản",
        "mục",
        "nghị",
        "thông",
        "tư",
        "luật",
        "chính",
        "sách",
        "khách",
        "sản",
        "phẩm",
        "dịch",
        "vụ",
        "ngày",
        "tháng",
        "năm",
        "thời",
        "hạn",
        "mức",
        "phí",
        "lãi",
        "suất",
        "tổng",
        "số",
        "trường",
        "hợp",
        "từ",
        "đến",
        "trong",
        "tại",
        "của",
        "cho",
        "với",
        "khi",
        "nếu",
        "nhưng",
        "chương",
        "trình",
        "hợp",
        "tác",
        "tập",
        "đoàn",
        "vnd",
        "vnđ",
        "usd",
        "eur",
        "tp",
        "tp.",
    }
)

_VN_STOPWORDS: frozenset[str] = frozenset(
    {
        "là",
        "và",
        "của",
        "cho",
        "với",
        "tại",
        "trong",
        "các",
        "những",
        "một",
        "được",
        "theo",
        "này",
        "đó",
        "khi",
        "nếu",
        "thì",
        "để",
        "về",
        "từ",
        "đến",
        "có",
        "sẽ",
        "đã",
        "đang",
        "bị",
        "do",
        "vì",
        "nhưng",
        "hoặc",
        "cũng",
        "rất",
        "chỉ",
        "lại",
        "còn",
        "mà",
        "như",
        "sau",
        "trước",
        "trên",
        "dưới",
    }
)


@dataclass(frozen=True, slots=True)
class NormalizedCurrency:
    currency: str
    amount: float
    span: tuple[int, int]


@dataclass(frozen=True, slots=True)
class NormalizedDate:
    year: int | None
    month: int | None
    day: int | None
    span: tuple[int, int]

    def is_compatible(self, other: NormalizedDate) -> bool:
        if self.year is not None and other.year is not None and self.year != other.year:
            return False
        if self.month is not None and other.month is not None and self.month != other.month:
            return False
        if self.day is not None and other.day is not None and self.day != other.day:
            return False
        return True


def _parse_vn_number(raw: str, *, prefer_decimal: bool = False) -> float:
    """Parse Vietnamese formatted number (`1.500.000`, `1,5`, `12.5`, `1,500,000`)."""
    s = raw.strip()
    has_dot = "." in s
    has_comma = "," in s

    if not has_dot and not has_comma:
        return float(s)

    if prefer_decimal:
        if has_comma and not has_dot:
            if _THOUSAND_COMMA_RE.match(s):
                return float(s.replace(",", ""))
            return float(s.replace(",", "."))
        if has_dot and not has_comma:
            if s.count(".") >= 2:
                return float(s.replace(".", ""))
            return float(s)
        if s.rfind(",") > s.rfind("."):
            return float(s.replace(".", "").replace(",", "."))
        return float(s.replace(",", ""))

    if has_dot and has_comma:
        if s.rfind(",") > s.rfind("."):
            return float(s.replace(".", "").replace(",", "."))
        return float(s.replace(",", ""))
    if has_dot and _THOUSAND_DOT_RE.match(s):
        return float(s.replace(".", ""))
    if has_comma and _THOUSAND_COMMA_RE.match(s):
        return float(s.replace(",", ""))
    return float(s.replace(",", "."))


def _overlaps_any(span: tuple[int, int], used: list[tuple[int, int]]) -> bool:
    s, e = span
    for us, ue in used:
        if s < ue and e > us:
            return True
    return False


def extract_currencies(lowered_text: str) -> tuple[list[NormalizedCurrency], list[tuple[int, int]]]:
    """Extract and normalize currencies from NFKC-lowercased text."""
    if not _HAS_DIGIT_RE.search(lowered_text):
        return [], []

    currencies: list[NormalizedCurrency] = []
    spans: list[tuple[int, int]] = []

    for m in _CURRENCY_MULT_RE.finditer(lowered_text):
        span = m.span()
        val = _parse_vn_number(m.group(1), prefer_decimal=True)
        mult = _VND_MULTIPLIER_MAP[m.group(2)]
        currencies.append(NormalizedCurrency("VND", val * mult, span))
        spans.append(span)

    if "đ" in lowered_text or "vnd" in lowered_text or "₫" in lowered_text:
        for m in _CURRENCY_VND_RE.finditer(lowered_text):
            span = m.span()
            if _overlaps_any(span, spans):
                continue
            val = _parse_vn_number(m.group(1), prefer_decimal=False)
            currencies.append(NormalizedCurrency("VND", val, span))
            spans.append(span)

    if "$" in lowered_text or "€" in lowered_text or "usd" in lowered_text or "eur" in lowered_text:
        for m in _CURRENCY_FX_RE.finditer(lowered_text):
            span = m.span()
            if _overlaps_any(span, spans):
                continue
            if m.group(1):
                code = "USD" if m.group(1) == "$" else "EUR"
                val = _parse_vn_number(m.group(2), prefer_decimal=False)
            else:
                code = m.group(4).upper()
                val = _parse_vn_number(m.group(3), prefer_decimal=False)
            currencies.append(NormalizedCurrency(code, val, span))
            spans.append(span)

    return currencies, spans


def extract_dates(lowered_text: str) -> tuple[list[NormalizedDate], list[tuple[int, int]]]:
    """Extract and normalize Vietnamese and ISO dates from NFKC-lowercased text."""
    if not _HAS_DIGIT_RE.search(lowered_text):
        return [], []

    dates: list[NormalizedDate] = []
    spans: list[tuple[int, int]] = []
    excluded = [m.span() for m in _LEGAL_DECREE_RE.finditer(lowered_text)] if "/" in lowered_text else []

    def _add(y: int | None, mo: int | None, d: int | None, span: tuple[int, int]) -> None:
        if _overlaps_any(span, spans) or (excluded and _overlaps_any(span, excluded)):
            return
        if mo is not None and not (1 <= mo <= 12):
            return
        if d is not None and not (1 <= d <= 31):
            return
        dates.append(NormalizedDate(y, mo, d, span))
        spans.append(span)

    if "tháng" in lowered_text:
        for m in _DATE_VN_FULL_RE.finditer(lowered_text):
            _add(int(m.group(3)), int(m.group(2)), int(m.group(1)), m.span())
        for m in _DATE_VN_DM_RE.finditer(lowered_text):
            _add(None, int(m.group(2)), int(m.group(1)), m.span())
        for m in _DATE_VN_MY_RE.finditer(lowered_text):
            _add(int(m.group(2)), int(m.group(1)), None, m.span())

    if "-" in lowered_text:
        for m in _DATE_ISO_RE.finditer(lowered_text):
            _add(int(m.group(1)), int(m.group(2)), int(m.group(3)), m.span())

    if "/" in lowered_text or "-" in lowered_text or "." in lowered_text:
        for m in _DATE_DMY_RE.finditer(lowered_text):
            _add(int(m.group(3)), int(m.group(2)), int(m.group(1)), m.span())

    if "năm" in lowered_text:
        for m in _DATE_YEAR_RE.finditer(lowered_text):
            _add(int(m.group(1)), None, None, m.span())

    return dates, spans


def extract_percentages_and_numbers(
    lowered_text: str,
    consumed_spans: Sequence[tuple[int, int]],
) -> tuple[list[float], list[float]]:
    """Extract percentages and remaining plain numbers outside already-consumed spans."""
    if not _HAS_DIGIT_RE.search(lowered_text):
        return [], []

    used = list(consumed_spans)
    if "/" in lowered_text:
        for m in _LEGAL_DECREE_RE.finditer(lowered_text):
            used.append(m.span())

    percentages: list[float] = []
    if "%" in lowered_text or "phần trăm" in lowered_text:
        for m in _PERCENT_RE.finditer(lowered_text):
            span = m.span()
            if _overlaps_any(span, used):
                continue
            try:
                percentages.append(_parse_vn_number(m.group(1), prefer_decimal=True))
            except ValueError:
                pass
            used.append(span)

    numbers: list[float] = []
    for m in _PLAIN_NUM_RE.finditer(lowered_text):
        span = m.span()
        if _overlaps_any(span, used):
            continue
        try:
            numbers.append(_parse_vn_number(m.group(1), prefer_decimal=False))
        except ValueError:
            pass
        used.append(span)

    return percentages, numbers


def _is_acronym_or_code(tok: str) -> bool:
    if len(tok) < 2:
        return False
    has_upper = False
    for ch in tok:
        if ch.isupper():
            has_upper = True
        elif not (ch.isdigit() or ch in "-/"):
            return False
    return has_upper


def _is_capitalized_word(tok: str) -> bool:
    return len(tok) >= 2 and tok[0].isupper() and any(ch.isalpha() for ch in tok)


def _extract_entities_from_original(claim_text: str) -> list[str]:
    """Fast linear-time entity/acronym/code extractor on cased claim text."""
    matches = list(_ENTITY_TOKEN_RE.finditer(claim_text))
    if not matches:
        return []

    entities: list[str] = []
    seen: set[str] = set()
    n = len(matches)
    i = 0

    def _add_entity(val: str) -> None:
        cleaned = val.strip()
        low = cleaned.lower()
        if len(cleaned) < 2 or low in _ENTITY_STOPWORDS or low in seen:
            return
        seen.add(low)
        entities.append(cleaned)

    while i < n:
        tok = matches[i].group(0)
        tok_low = tok.lower()

        # 1. All-caps acronym or SKU/legal code (e.g., VNPT, SKU-9999, NĐ-CP, 15/2026/NĐ-CP)
        if _is_acronym_or_code(tok):
            _add_entity(tok)
            i += 1
            continue

        # 2. Sequence of capitalized Vietnamese words (proper nouns / organizations / locations)
        if _is_capitalized_word(tok):
            j = i + 1
            while j < n:
                nxt = matches[j].group(0)
                # Ensure adjacent in text (only whitespace between)
                between = claim_text[matches[j - 1].end() : matches[j].start()]
                if between.strip() != "":
                    break
                if _is_capitalized_word(nxt) and not _is_acronym_or_code(nxt):
                    j += 1
                else:
                    break

            seq_tokens = [matches[k].group(0) for k in range(i, j)]
            if len(seq_tokens) >= 2:
                # Strip leading generic sentence-start words like "Ngân hàng", "Theo", "Tập đoàn"
                start_idx = 0
                while start_idx < len(seq_tokens) - 1 and seq_tokens[start_idx].lower() in _ENTITY_STOPWORDS:
                    start_idx += 1
                phrase = " ".join(seq_tokens[start_idx:])
                if any(w.lower() not in _ENTITY_STOPWORDS for w in seq_tokens[start_idx:]):
                    _add_entity(phrase)
            elif i > 0 and tok_low not in _ENTITY_STOPWORDS:
                # Mid-sentence single proper noun (e.g., `Vingroup`, `Vietcombank`)
                prefix = claim_text[max(0, matches[i].start() - 2) : matches[i].start()]
                if ":" not in prefix and "-" not in prefix and "•" not in prefix:
                    _add_entity(tok)

            i = j
            continue

        i += 1

    return entities


def _values_match(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6)


def _content_tokens(lowered_text: str) -> set[str]:
    return {t for t in _CONTENT_WORD_RE.findall(lowered_text) if t not in _VN_STOPWORDS}


class FastSymbolicExtractor:
    """Sub-2ms symbolic verifier for Vietnamese numbers, currencies, dates, negation, and entities."""

    def extract(
        self,
        claim_text: str,
        evidence_texts: Sequence[str],
        *,
        full_context: str | None = None,
    ) -> SymbolicSignals:
        """Compare `claim_text` against `evidence_texts` (and optional `full_context`) in < 2 ms."""
        t0 = time.perf_counter()

        claim_norm = unicodedata.normalize("NFKC", claim_text).lower()
        ev_norms = [unicodedata.normalize("NFKC", ev).lower() for ev in evidence_texts]
        evidence_norm = " ".join(ev_norms)
        context_norm = (
            unicodedata.normalize("NFKC", full_context).lower()
            if full_context is not None
            else evidence_norm
        )

        # 1. Cues via Aho-Corasick (single O(n) pass)
        claim_cues = _AC_MATCHER.find_categories(claim_norm)
        ev_cues = _AC_MATCHER.find_categories(evidence_norm)

        # 2. Currencies
        claim_curr, claim_curr_spans = extract_currencies(claim_norm)
        ev_curr, ev_curr_spans = extract_currencies(evidence_norm)

        if "FREE" in claim_cues and not claim_curr:
            claim_curr.append(NormalizedCurrency("VND", 0.0, (0, 0)))
        if "FREE" in ev_cues and not ev_curr:
            ev_curr.append(NormalizedCurrency("VND", 0.0, (0, 0)))

        currency_mismatch = False
        if claim_curr and ev_curr:
            for cc in claim_curr:
                if not any(
                    ec.currency == cc.currency and _values_match(ec.amount, cc.amount)
                    for ec in ev_curr
                ):
                    currency_mismatch = True
                    break

        # 3. Dates
        claim_dates, claim_date_spans = extract_dates(claim_norm)
        ev_dates, ev_date_spans = extract_dates(evidence_norm)

        date_mismatch = False
        if claim_dates and ev_dates:
            for cd in claim_dates:
                if not any(cd.is_compatible(ed) for ed in ev_dates):
                    date_mismatch = True
                    break

        # 4. Percentages & Plain Numbers
        claim_pcts, claim_nums = extract_percentages_and_numbers(
            claim_norm, claim_curr_spans + claim_date_spans
        )
        ev_pcts, ev_nums = extract_percentages_and_numbers(
            evidence_norm, ev_curr_spans + ev_date_spans
        )

        numeric_mismatch = False
        if claim_pcts and ev_pcts:
            for cp in claim_pcts:
                if not any(_values_match(cp, ep) for ep in ev_pcts):
                    numeric_mismatch = True
                    break
        if not numeric_mismatch and claim_nums and ev_nums:
            for cn in claim_nums:
                if not any(_values_match(cn, en) for en in ev_nums):
                    numeric_mismatch = True
                    break

        # 5. Negation & Limitation flip (Aho-Corasick)
        negation_flip = False
        claim_tokens = _content_tokens(claim_norm)
        best_ev_norm = evidence_norm
        if len(ev_norms) > 1:
            best_overlap = -1
            ev_tokens: set[str] = set()
            for ev_s_norm in ev_norms:
                s_toks = _content_tokens(ev_s_norm)
                ev_tokens |= s_toks
                ov = len(claim_tokens & s_toks)
                if ov > best_overlap:
                    best_overlap = ov
                    best_ev_norm = ev_s_norm
        else:
            ev_tokens = _content_tokens(evidence_norm)

        overlap_count = len(claim_tokens & ev_tokens)
        has_topic_overlap = overlap_count >= 2 or (
            bool(claim_tokens) and (overlap_count / len(claim_tokens)) >= 0.25
        )

        if has_topic_overlap:
            if ("UPPER_BOUND" in claim_cues and "LOWER_BOUND" in ev_cues) or (
                "LOWER_BOUND" in claim_cues and "UPPER_BOUND" in ev_cues
            ):
                negation_flip = True
            elif ("FREE" in claim_cues and "PAID" in ev_cues) or (
                "PAID" in claim_cues and "FREE" in ev_cues
            ):
                negation_flip = True
            else:
                best_ev_cues = (
                    _AC_MATCHER.find_categories(best_ev_norm)
                    if len(ev_norms) > 1
                    else ev_cues
                )
                claim_has_neg = bool(claim_cues.get("NEGATION") or claim_cues.get("FREE"))
                ev_has_neg = bool(best_ev_cues.get("NEGATION") or best_ev_cues.get("FREE"))
                if claim_has_neg != ev_has_neg:
                    negation_flip = True

        # 6. Unmatched Entities
        unmatched_entities: list[str] = []
        for entity in _extract_entities_from_original(claim_text):
            ent_norm = unicodedata.normalize("NFKC", entity).lower()
            if ent_norm not in context_norm:
                unmatched_entities.append(entity)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 4)

        return SymbolicSignals(
            numeric_mismatch=numeric_mismatch,
            date_mismatch=date_mismatch,
            currency_mismatch=currency_mismatch,
            negation_flip=negation_flip,
            unmatched_entities=unmatched_entities,
            latency_ms=latency_ms,
        )
