"""Gate 6 Out-of-Domain Binary Evaluation on VietPS-Hallu (`data/external_vietps/postgenerate_gpt.csv`).

Maps 3-class ViHallu predictions (`no` vs `intrinsic|extrinsic`) to binary hallucination
detection (`0 = faithful / no`, `1 = hallucinated`) with zero fine-tuning.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from src.data.preprocess import LABELS, build_model_text


def _map_vietps_truth(val: object) -> int:
    s = str(val or "").strip().lower()
    if s in {"0", "no", "false", "factual", "faithful", "non-hallucinated", "consistent"}:
        return 0
    return 1


def evaluate_vietps_zero_tuning(
    vietps_csv: Path = Path("data/external_vietps/postgenerate_gpt.csv"),
    model_path: Path = Path("outputs/models/b0_tfidf_svm/model.joblib"),
    out_path: Path = Path("experiments/external_vietps_report.json"),
) -> dict[str, Any]:
    if not vietps_csv.exists():
        report = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "status": "dataset_not_found",
            "expected_path": str(vietps_csv).replace("\\", "/"),
            "instructions": (
                "Đặt tệp VietPS-Hallu `postgenerate_gpt.csv` (có các cột context, prompt/question, "
                "response/answer, label) vào `data/external_vietps/postgenerate_gpt.csv` rồi chạy lại "
                "`python -m src.evaluation.external_vietps`."
            ),
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return report

    df = pd.read_csv(vietps_csv)
    col_map = {c.lower().strip(): c for c in df.columns}
    ctx_col = col_map.get("context") or col_map.get("passage") or col_map.get("document")
    prm_col = col_map.get("prompt") or col_map.get("question") or col_map.get("query")
    rsp_col = col_map.get("response") or col_map.get("answer") or col_map.get("generation")
    lbl_col = col_map.get("label") or col_map.get("hallucination") or col_map.get("is_hallucinated")

    if not all([ctx_col, rsp_col, lbl_col]):
        raise ValueError(f"Unsupported VietPS-Hallu columns: {list(df.columns)}")

    std_df = pd.DataFrame(
        {
            "context": df[ctx_col].fillna("").astype(str),
            "prompt": df[prm_col].fillna("").astype(str) if prm_col else "",
            "response": df[rsp_col].fillna("").astype(str),
        }
    )
    y_true = [_map_vietps_truth(v) for v in df[lbl_col].tolist()]

    pipe = joblib.load(model_path)
    classes = list(pipe.named_steps["clf"].classes_)
    col_order = [classes.index(lbl) for lbl in LABELS]
    probs = pipe.predict_proba(build_model_text(std_df))[:, col_order]
    pred_3cls = [LABELS[i] for i in probs.argmax(axis=1)]
    y_pred = [0 if lbl == "no" else 1 for lbl in pred_3cls]

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": "completed",
        "dataset": str(vietps_csv).replace("\\", "/"),
        "model_checkpoint": str(model_path).replace("\\", "/"),
        "n_samples": len(y_true),
        "binary_f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "confusion_matrix_binary": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
        "prob_hallucinated_mean": round(float(np.mean(probs[:, 1] + probs[:, 2])), 4),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-tuning binary evaluation on VietPS-Hallu.")
    parser.add_argument(
        "--vietps-csv",
        type=Path,
        default=Path("data/external_vietps/postgenerate_gpt.csv"),
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("outputs/models/b0_tfidf_svm/model.joblib"),
    )
    parser.add_argument(
        "--out-path",
        type=Path,
        default=Path("experiments/external_vietps_report.json"),
    )
    args = parser.parse_args()
    res = evaluate_vietps_zero_tuning(args.vietps_csv, args.model_path, args.out_path)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
