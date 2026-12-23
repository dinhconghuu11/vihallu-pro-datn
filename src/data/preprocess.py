"""Text normalization (5-step NFKC SHA-256) and ViHallu dataframe preparation.

Locked normalization spec (AGENTS.md):
1. Unicode NFKC
2. lowercase (ONLY on the hash copy — original text is preserved intact!)
3. collapse consecutive whitespace to a single ASCII space
4. strip leading/trailing whitespace
5. SHA-256 hex digest (64 chars)
"""
from __future__ import annotations

import hashlib
import re
import unicodedata

import pandas as pd

LABELS: tuple[str, str, str] = ("no", "intrinsic", "extrinsic")
LABELS_UPPER: tuple[str, str, str] = ("NO", "INTRINSIC", "EXTRINSIC")
LABEL2ID: dict[str, int] = {lbl: idx for idx, lbl in enumerate(LABELS)}
ID2LABEL: dict[int, str] = {idx: lbl for idx, lbl in enumerate(LABELS)}

_WHITESPACE_RE = re.compile(r"\s+")


def normalize_for_hash(text: str) -> str:
    """Return canonical string for anti-leakage grouping & hashing without altering raw text."""
    s = unicodedata.normalize("NFKC", str(text or ""))
    s = s.lower()
    s = _WHITESPACE_RE.sub(" ", s)
    return s.strip()


def compute_context_hash(context: str) -> str:
    """Compute locked 64-char SHA-256 hex digest using the 5-step NFKC pipeline."""
    canonical = normalize_for_hash(context)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def normalize_label(raw: object) -> str:
    """Normalize label string to lowercase canonical ViHallu label (`no|intrinsic|extrinsic`)."""
    val = str(raw or "").strip().lower()
    if val in LABEL2ID:
        return val
    raise ValueError(f"Unsupported ViHallu label: {raw!r}. Expected one of {LABELS}.")


def clean_dataframe(df: pd.DataFrame, *, require_label: bool = False) -> pd.DataFrame:
    """Preserve raw `context`/`prompt`/`response` while adding `context_hash`."""
    out = df.copy()
    for col in ("context", "prompt", "response"):
        if col not in out.columns:
            raise ValueError(f"Missing required column: {col}")
        out[col] = out[col].fillna("").astype(str)

    if "id" not in out.columns:
        out["id"] = [f"row-{i}" for i in range(len(out))]
    else:
        out["id"] = out["id"].fillna("").astype(str)

    if "label" in out.columns:
        non_empty = out["label"].notna() & (out["label"].astype(str).str.strip() != "")
        out.loc[non_empty, "label"] = out.loc[non_empty, "label"].map(normalize_label)
    elif require_label:
        raise ValueError("Missing required column: label")

    out["context_hash"] = out["context"].map(compute_context_hash)
    return out


def build_model_text(df: pd.DataFrame) -> pd.Series:
    """Build combined text representation aligned with DSC_2025 baseline."""
    return (
        "CTX: "
        + df["context"].fillna("").astype(str)
        + " \nPRM: "
        + df["prompt"].fillna("").astype(str)
        + " \nRSP: "
        + df["response"].fillna("").astype(str)
    )


def format_single_text(context: str, prompt: str, response: str) -> str:
    """Format a single `(context, prompt, response)` triplet identically to `build_model_text`."""
    return f"CTX: {context} \nPRM: {prompt} \nRSP: {response}"
