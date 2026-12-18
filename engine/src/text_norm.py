"""Text normalization and deterministic SHA-256 hashing for ViHallu Enterprise v2.0.

Contract (AGENTS.md §3):
1. Unicode NFKC normalization
2. Lowercase (ONLY on the copy used for hashing; never mutate original text)
3. Collapse consecutive whitespace characters into a single ASCII space
4. Strip leading and trailing whitespace
5. SHA-256 hex digest (64 lowercase hex characters)

All `char_span` offsets MUST be calculated on the original, unmodified strings.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata

_WHITESPACE_RE = re.compile(r"\s+")


def normalize_for_hash(text: str) -> str:
    """Apply steps 1-4 of the canonical normalization pipeline to a copy of `text`."""
    # 1. NFKC normalization
    normalized = unicodedata.normalize("NFKC", text)
    # 2. Lowercase (only on this hash copy)
    normalized = normalized.lower()
    # 3. Collapse consecutive whitespace into a single ASCII space
    normalized = _WHITESPACE_RE.sub(" ", normalized)
    # 4. Strip leading/trailing whitespace
    normalized = normalized.strip()
    return normalized


def compute_context_hash(context: str) -> str:
    """Compute the 64-character SHA-256 hex digest for `context` using the 5-step rule."""
    normalized = normalize_for_hash(context)
    # 5. SHA-256 digest
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def normalize_for_matching(text: str) -> str:
    """Normalize a separate copy of `text` for lexical/symbolic matching (never for char_span)."""
    return normalize_for_hash(text)
