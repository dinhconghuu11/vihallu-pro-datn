"""Standard ViHallu evaluation metrics: Macro-F1, Accuracy, per-class F1, 3x3 Confusion Matrix, ECE."""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from src.data.preprocess import LABELS


def _normalize_labels(seq: Sequence[str]) -> list[str]:
    return [str(x).strip().lower() for x in seq]


def compute_ece(
    y_true: Sequence[str],
    probs: np.ndarray,
    *,
    n_bins: int = 10,
) -> float:
    """Expected Calibration Error (ECE) for 3-class probability predictions."""
    y_norm = _normalize_labels(y_true)
    label_to_idx = {lbl: i for i, lbl in enumerate(LABELS)}
    y_idx = np.array([label_to_idx[y] for y in y_norm], dtype=int)
    probs_arr = np.asarray(probs, dtype=float)
    confidences = probs_arr.max(axis=1)
    predictions = probs_arr.argmax(axis=1)
    accuracies = (predictions == y_idx).astype(float)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(1, len(y_idx))
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (confidences > lo) & (confidences <= hi) if i > 0 else (confidences >= lo) & (confidences <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(accuracies[mask].mean()) - float(confidences[mask].mean()))
    return round(float(ece), 4)


def compute_classification_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    probs: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute canonical Macro-F1, Accuracy, per-class F1, and 3x3 confusion matrix [no, intrinsic, extrinsic]."""
    yt = _normalize_labels(y_true)
    yp = _normalize_labels(y_pred)

    macro_f1 = float(f1_score(yt, yp, labels=list(LABELS), average="macro", zero_division=0))
    acc = float(accuracy_score(yt, yp))
    per_class_f1_arr = f1_score(yt, yp, labels=list(LABELS), average=None, zero_division=0)
    cm = confusion_matrix(yt, yp, labels=list(LABELS)).tolist()

    result: dict[str, Any] = {
        "n_samples": len(yt),
        "macro_f1": round(macro_f1, 4),
        "accuracy": round(acc, 4),
        "per_class_f1": {
            lbl: round(float(per_class_f1_arr[idx]), 4) for idx, lbl in enumerate(LABELS)
        },
        "confusion_matrix": cm,
        "labels_order": list(LABELS),
    }
    if probs is not None:
        result["ece"] = compute_ece(yt, probs)
    return result


def format_classification_report(y_true: Sequence[str], y_pred: Sequence[str]) -> str:
    yt = _normalize_labels(y_true)
    yp = _normalize_labels(y_pred)
    return classification_report(yt, yp, labels=list(LABELS), digits=4, zero_division=0)
