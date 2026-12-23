"""Evaluation metrics, EDA, structured error analysis, and external VietPS-Hallu evaluation."""
from src.evaluation.metrics import (
    compute_classification_metrics,
    compute_ece,
    format_classification_report,
)

__all__ = [
    "compute_classification_metrics",
    "compute_ece",
    "format_classification_report",
]
