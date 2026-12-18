"""Vietnamese Claim & Sentence Splitter with exact `char_span` preservation.

Guarantees:
- Every returned `char_span = (start, end)` is computed strictly on the original,
  unmodified input string: `original[start:end] == segment.text` always holds.
- Preserves Vietnamese abbreviations (`TP. HCM`, `PGS. TS.`, `NĐ-CP`, `v.v.`),
  legal references (`Điều 2.1`, `Khoản 3.a`, `Mục 1.2`), decimals (`12.5%`),
  Vietnamese currency (`1.500.000đ`, `1.5tr`), dates (`15.03.2026`), and list numbering.
- Carries preceding sentence context (`contextualized_text`) for claims beginning
  with demonstrative / anaphoric pronouns (`đơn vị này`, `này`, `đó`, `họ`, `ông ấy`, ...).
"""
from __future__ import annotations

from dataclasses import dataclass
import re

# Abbreviations (lowercased, without trailing dot) that should NOT trigger sentence splits
_PROTECTED_ABBREVIATIONS: frozenset[str] = frozenset(
    {
        "tp",
        "t.p",
        "ts",
        "ths",
        "pgs",
        "gs",
        "ks",
        "bs",
        "cn",
        "ds",
        "mr",
        "mrs",
        "ms",
        "dr",
        "prof",
        "st",
        "p",
        "q",
        "h",
        "tt",
        "tx",
        "đ",
        "số",
        "tr",
        "v",
        "vv",
        "v.v",
        "no",
        "inc",
        "ltd",
        "co",
        "corp",
        "vs",
        "etc",
        "eg",
        "e.g",
        "ie",
        "i.e",
    }
)

# Legal section keywords that may precede dotted numbering such as `Điều 2.1`, `Khoản 3.a`, `Điểm a.`
_LEGAL_PREFIX_RE = re.compile(
    r"(?:điều|khoản|mục|điểm|chương|phần|phụ\s+lục)\s+[0-9a-zA-ZđĐ]+(?:\.[0-9a-zA-ZđĐ]+)*$",
    re.IGNORECASE,
)

# Line-start list marker like `1.`, `12.`, `a.`, `I.`
_LIST_MARKER_RE = re.compile(r"^[ \t]*(?:[-•*][ \t]+)?(?:\d{1,3}|[a-zA-Z]|[ivxIVX]{1,4})$")

# Token immediately before a period
_WORD_BEFORE_DOT_RE = re.compile(r"([A-Za-zÀ-ỹà-ỹ0-9_]+(?:\.[A-Za-zÀ-ỹà-ỹ0-9_]+)*)$")

# Optional leading discourse connector followed by Vietnamese demonstrative/anaphoric reference
_ANAPHORA_START_RE = re.compile(
    r"^\s*"
    r"(?:(?:tuy\s+nhiên|ngoài\s+ra|bên\s+cạnh\s+đó|do\s+đó|vì\s+vậy|vì\s+thế|đồng\s+thời|"
    r"sau\s+đó|hơn\s+nữa|mặt\s+khác|theo\s+đó|qua\s+đó|từ\s+đó|thêm\s+vào\s+đó|"
    r"nhưng|và|còn|riêng)\s*,?\s*)?"
    r"(?:"
    r"đơn\s+vị\s+này|đơn\s+vị\s+đó|"
    r"cơ\s+quan\s+này|cơ\s+quan\s+đó|"
    r"tổ\s+chức\s+này|tổ\s+chức\s+đó|"
    r"công\s+ty\s+này|công\s+ty\s+đó|"
    r"doanh\s+nghiệp\s+này|doanh\s+nghiệp\s+đó|"
    r"ngân\s+hàng\s+này|ngân\s+hàng\s+đó|"
    r"chính\s+sách\s+này|chính\s+sách\s+đó|"
    r"quy\s+định\s+này|quy\s+định\s+đó|"
    r"sản\s+phẩm\s+này|sản\s+phẩm\s+đó|"
    r"dịch\s+vụ\s+này|dịch\s+vụ\s+đó|"
    r"gói\s+này|gói\s+đó|"
    r"khoản\s+này|khoản\s+đó|"
    r"mức\s+này|mức\s+đó|"
    r"điều\s+này|điều\s+đó|"
    r"việc\s+này|việc\s+đó|"
    r"người\s+này|người\s+đó|"
    r"ông\s+ấy|bà\s+ấy|anh\s+ấy|chị\s+ấy|cô\s+ấy|họ|nó|chúng|"
    r"này|đó"
    r")(?:\b|[\s,;:.!?])",
    re.IGNORECASE,
)

_CLOSING_CHARS = frozenset({'"', "'", ")", "]", "}", "”", "’", "»"})


@dataclass(frozen=True)
class TextSpanSegment:
    """A raw substring extracted directly from the original text with exact offsets."""

    index: int
    text: str
    char_span: tuple[int, int]


@dataclass(frozen=True)
class SplitClaim:
    """An atomic claim extracted from a model response with exact `char_span`."""

    claim_index: int
    text: str
    char_span: tuple[int, int]
    contextualized_text: str
    has_anaphora: bool = False
    antecedent_text: str | None = None


def _is_non_breaking_dot(text: str, dot_idx: int, line_start: int) -> bool:
    """Return True if the period at `dot_idx` should NOT end a sentence/claim."""
    n = len(text)
    prev_ch = text[dot_idx - 1] if dot_idx > 0 else ""
    next_ch = text[dot_idx + 1] if dot_idx + 1 < n else ""

    # 1. Decimal / thousand-separated numbers / dotted dates / legal numbering: `12.5%`, `1.500.000đ`, `2.1`, `15.03.2026`
    if prev_ch.isdigit() and next_ch.isdigit():
        return True

    # 2. Sub-clause like `Khoản 3.a`, `Điều 2.1.b`
    if prev_ch.isdigit() and next_ch.isalpha():
        after_next = text[dot_idx + 2] if dot_idx + 2 < n else ""
        if after_next == "" or not after_next.isalnum() or next_ch.islower():
            return True

    # 3. Inside URL / domain / email / tight abbreviation (`TP.HCM`, `v2.0`, `example.com`)
    if prev_ch.isalnum() and next_ch and not next_ch.isspace() and next_ch not in _CLOSING_CHARS and next_ch != ".":
        return True

    # 4. Line-start numbered list markers (`1. ...`, `2. ...`, `a. ...`)
    line_prefix = text[line_start:dot_idx]
    if _LIST_MARKER_RE.match(line_prefix):
        return True

    # 5. Legal references before dot (`Điều 2.`, `Khoản 3.`, `Điểm a.`)
    before_window = text[max(line_start, dot_idx - 32) : dot_idx]
    if _LEGAL_PREFIX_RE.search(before_window):
        return True

    # 6. Known abbreviations (`TP. HCM`, `PGS. TS.`, `v.v.`, `Mr.`, ...)
    m = _WORD_BEFORE_DOT_RE.search(before_window)
    if m:
        token = m.group(1).lower()
        if token in _PROTECTED_ABBREVIATIONS:
            # Special case: if `v.v.` is at the end of text or directly before newline, allow split after it
            if token in {"v.v", "vv"} and (next_ch == "" or next_ch in "\r\n"):
                return False
            return True
        # Single uppercase initial followed by space and another uppercase word (e.g., `Nguyễn V. A`, `Q. 1`)
        if len(token) == 1 and prev_ch.isalpha() and prev_ch.isupper():
            # Peek past spaces
            k = dot_idx + 1
            while k < n and text[k] in " \t":
                k += 1
            if k < n and (text[k].isupper() or text[k].isdigit()):
                return True

    return False


def _trim_span(text: str, start: int, end: int) -> tuple[int, int] | None:
    """Trim leading/trailing whitespace by adjusting indices on `text` directly."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if start >= end:
        return None
    return (start, end)


def split_sentences_with_spans(
    text: str,
    *,
    split_on_semicolon: bool = False,
) -> list[TextSpanSegment]:
    """Split Vietnamese `text` into segments with exact `(start, end)` spans on `text`."""
    if not text or not text.strip():
        return []

    raw_ranges: list[tuple[int, int]] = []
    n = len(text)
    seg_start = 0
    line_start = 0
    i = 0

    while i < n:
        ch = text[i]

        # Handle line breaks (`\r\n` or `\n`)
        if ch in "\r\n":
            trimmed = _trim_span(text, seg_start, i)
            if trimmed is not None:
                raw_ranges.append(trimmed)
            while i < n and text[i] in "\r\n":
                i += 1
            seg_start = i
            line_start = i
            continue

        # Handle semicolons for claim-level decomposition
        if split_on_semicolon and ch == ";":
            end_pos = i + 1
            while end_pos < n and text[end_pos] in _CLOSING_CHARS:
                end_pos += 1
            trimmed = _trim_span(text, seg_start, end_pos)
            if trimmed is not None:
                raw_ranges.append(trimmed)
            seg_start = end_pos
            i = end_pos
            continue

        # Handle strong sentence-ending punctuation
        if ch in ".!?…":
            if ch == ".":
                # Handle ellipsis `...`
                if i + 1 < n and text[i + 1] == ".":
                    j = i
                    while j < n and text[j] == ".":
                        j += 1
                    end_pos = j
                    while end_pos < n and text[end_pos] in _CLOSING_CHARS:
                        end_pos += 1
                    # Split after ellipsis if followed by end-of-text, newline, or space + uppercase
                    if end_pos >= n or text[end_pos] in "\r\n":
                        trimmed = _trim_span(text, seg_start, end_pos)
                        if trimmed is not None:
                            raw_ranges.append(trimmed)
                        seg_start = end_pos
                        i = end_pos
                        continue
                    k = end_pos
                    while k < n and text[k] in " \t":
                        k += 1
                    if k < n and text[k].isupper():
                        trimmed = _trim_span(text, seg_start, end_pos)
                        if trimmed is not None:
                            raw_ranges.append(trimmed)
                        seg_start = end_pos
                        i = end_pos
                        continue
                    i = end_pos
                    continue

                if _is_non_breaking_dot(text, i, line_start):
                    i += 1
                    continue

            # Consume repeated `!`/`?` (e.g. `?!`, `!!`) and immediate closing quotes/parens
            end_pos = i + 1
            while end_pos < n and text[end_pos] in "!?…":
                end_pos += 1
            while end_pos < n and text[end_pos] in _CLOSING_CHARS:
                end_pos += 1

            # Require whitespace or EOF after boundary punctuation (prevents splitting `a!b`)
            if end_pos >= n or text[end_pos].isspace():
                trimmed = _trim_span(text, seg_start, end_pos)
                if trimmed is not None:
                    raw_ranges.append(trimmed)
                seg_start = end_pos
                i = end_pos
                continue

        i += 1

    # Tail segment
    if seg_start < n:
        trimmed = _trim_span(text, seg_start, n)
        if trimmed is not None:
            raw_ranges.append(trimmed)

    segments: list[TextSpanSegment] = []
    for idx, (start, end) in enumerate(raw_ranges):
        segments.append(
            TextSpanSegment(
                index=idx,
                text=text[start:end],
                char_span=(start, end),
            )
        )
    return segments


class ClaimSplitter:
    """Vietnamese Claim Splitter for ViHallu Enterprise v2.0.

    Splits an LLM `response` into atomic claims with exact `char_span` on the
    unmodified `response` string and carries preceding sentence context when a
    claim opens with a Vietnamese demonstrative / anaphoric pronoun.
    """

    def __init__(self, *, split_on_semicolon: bool = True) -> None:
        self.split_on_semicolon = split_on_semicolon

    @staticmethod
    def starts_with_anaphora(text: str) -> bool:
        """Check whether `text` begins with a Vietnamese demonstrative/anaphoric reference."""
        return bool(_ANAPHORA_START_RE.match(text))

    def split(self, response: str) -> list[SplitClaim]:
        """Split `response` into a list of `SplitClaim` preserving exact `char_span`."""
        segments = split_sentences_with_spans(
            response,
            split_on_semicolon=self.split_on_semicolon,
        )

        claims: list[SplitClaim] = []
        prev_text: str | None = None

        for idx, seg in enumerate(segments):
            has_anaphora = prev_text is not None and self.starts_with_anaphora(seg.text)
            if has_anaphora and prev_text is not None:
                contextualized = f"{prev_text} {seg.text}"
                antecedent = prev_text
            else:
                contextualized = seg.text
                antecedent = None

            claims.append(
                SplitClaim(
                    claim_index=idx,
                    text=seg.text,
                    char_span=seg.char_span,
                    contextualized_text=contextualized,
                    has_anaphora=has_anaphora,
                    antecedent_text=antecedent,
                )
            )
            prev_text = seg.text

        return claims
