"""Vietnamese PII Scrubber (CCCD 12 digits, VN phone numbers, bank accounts).

CRITICAL ARCHITECTURAL RULE (AGENTS.md):
  `PIIScrubber` MUST ONLY execute AFTER AI Inference and immediately BEFORE
  writing to `audit_logs`, application logs, or `feedback_pool`.
  It MUST NEVER run prior to AI Inference so claims & char_span remain exact.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

# 1. Context-anchored bank account numbers (8-19 digits following VN bank/account cue)
_BANK_CONTEXT_RE = re.compile(
    r"(?i)"
    r"(\b(?:stk|số\s*tài\s*khoản|so\s*tai\s*khoan|tài\s*khoản|tai\s*khoan|"
    r"tk(?:\s*ngân\s*hàng)?|account(?:\s*number)?|acct(?:\s*no\.?)?|"
    r"vietcombank|techcombank|vietinbank|bidv|agribank|mbbank|vpbank|tpbank|"
    r"sacombank|hdbank|acb|vib|ocb|shb|msb|vcb|tcb|mb)"
    r"(?:\s*(?:số|so|no\.?|#|:|-))*\s*)"
    r"((?:\d[\s.\-]?){7,18}\d)(?!\d)"
)

# 2. Standalone 13-19 digit bank/payment card numbers (e.g. NAPAS 9704..., Visa/MC 16-digit)
_STANDALONE_BANK_CARD_RE = re.compile(
    r"(?<!\d)(?:\d{4}[\s.\-]?){3}\d{1,7}(?!\d)|(?<!\d)\d{13,19}(?!\d)"
)

# 3. Vietnamese CCCD: exact 12 digits (continuous or grouped in 3-3-3-3 / 4-4-4)
_CCCD_RE = re.compile(
    r"(?<!\d)(?:\d{12}|\d{3}[\s.\-]\d{3}[\s.\-]\d{3}[\s.\-]\d{3}|\d{4}[\s.\-]\d{4}[\s.\-]\d{4})(?!\d)"
)

# 4. Vietnamese phone numbers:
#    - Mobile: 0(3|5|7|8|9)x + 7 digits (10 digits), or (+84|84)(3|5|7|8|9)x + 7 digits
#    - Landline: 02x + 8 digits (11 digits), or (+84|84)2x + 8 digits
_VN_PHONE_RE = re.compile(
    r"(?<!\d)(?:\+84|84|0)[\s.\-]?"
    r"(?:"
    r"(?:3[2-9]|5[25689]|7[06-9]|8[1-9]|9[0-9])(?:[\s.\-]?\d){7}"
    r"|"
    r"2\d(?:[\s.\-]?\d){8}"
    r")(?!\d)"
)


@dataclass(frozen=True)
class ScrubResult:
    text: str
    entities_found: int
    counts: dict[str, int] = field(default_factory=dict)


class PIIScrubber:
    """Deterministic Vietnamese PII redactor for post-inference logging & persistence."""

    MASK_CCCD = "[REDACTED_CCCD]"
    MASK_PHONE = "[REDACTED_PHONE]"
    MASK_BANK = "[REDACTED_BANK_ACCOUNT]"

    def scrub(self, text: str) -> ScrubResult:
        if not text:
            return ScrubResult(text=text, entities_found=0, counts={})

        counts: dict[str, int] = {"bank_account": 0, "cccd": 0, "phone": 0}
        result = text

        # Step 1: Context-anchored bank account numbers
        def _replace_bank_ctx(match: re.Match[str]) -> str:
            digits = re.sub(r"\D", "", match.group(2))
            if 8 <= len(digits) <= 19:
                counts["bank_account"] += 1
                return f"{match.group(1)}{self.MASK_BANK}"
            return match.group(0)

        result = _BANK_CONTEXT_RE.sub(_replace_bank_ctx, result)

        # Step 2: Standalone 13-19 digit bank/card numbers
        def _replace_bank_standalone(match: re.Match[str]) -> str:
            digits = re.sub(r"\D", "", match.group(0))
            if 13 <= len(digits) <= 19:
                counts["bank_account"] += 1
                return self.MASK_BANK
            return match.group(0)

        result = _STANDALONE_BANK_CARD_RE.sub(_replace_bank_standalone, result)

        # Step 3: Vietnamese 12-digit CCCD
        def _replace_cccd(match: re.Match[str]) -> str:
            digits = re.sub(r"\D", "", match.group(0))
            if len(digits) == 12:
                counts["cccd"] += 1
                return self.MASK_CCCD
            return match.group(0)

        result = _CCCD_RE.sub(_replace_cccd, result)

        # Step 4: Vietnamese phone numbers
        def _replace_phone(match: re.Match[str]) -> str:
            counts["phone"] += 1
            return self.MASK_PHONE

        result = _VN_PHONE_RE.sub(_replace_phone, result)

        total = sum(counts.values())
        non_zero = {k: v for k, v in counts.items() if v > 0}
        return ScrubResult(text=result, entities_found=total, counts=non_zero)

    def scrub_structure(self, value: Any) -> tuple[Any, int]:
        """Recursively scrub all string leaves in a JSON-compatible dict/list."""
        if isinstance(value, str):
            res = self.scrub(value)
            return res.text, res.entities_found
        if isinstance(value, list):
            total = 0
            out_list = []
            for item in value:
                scrubbed, n = self.scrub_structure(item)
                out_list.append(scrubbed)
                total += n
            return out_list, total
        if isinstance(value, dict):
            total = 0
            out_dict = {}
            for k, v in value.items():
                scrubbed, n = self.scrub_structure(v)
                out_dict[k] = scrubbed
                total += n
            return out_dict, total
        return value, 0
