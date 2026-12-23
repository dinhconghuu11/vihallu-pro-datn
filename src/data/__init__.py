"""Data preprocessing, anti-leakage P0/P1 splitting, and Smart Truncation dataset loaders."""
from src.data.preprocess import (
    ID2LABEL,
    LABEL2ID,
    LABELS,
    LABELS_UPPER,
    build_model_text,
    clean_dataframe,
    compute_context_hash,
    normalize_for_hash,
)

__all__ = [
    "LABELS",
    "LABELS_UPPER",
    "LABEL2ID",
    "ID2LABEL",
    "normalize_for_hash",
    "compute_context_hash",
    "clean_dataframe",
    "build_model_text",
]
