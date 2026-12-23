"""RQ4 Out-of-Domain Binary Evaluation on VietPS-Hallu (Mục 11.1 — Zero Tuning).

Evaluates frozen P1 checkpoints (`b0_tfidf_svm`, `b1_xlmr`, `b2_evidence`) on
`data/external_vietps/postgenerate_gpt.csv` without any threshold tuning or weight changes.
Maps 3-class predictions: `no` -> 0 (NON-HALLUCINATION), `intrinsic|extrinsic` -> 1 (HALLUCINATION).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedShuffleSplit

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.pipeline import HallucinationService  # noqa: E402


def _map_vietps_truth(val: Any) -> int:
    s = str(val or "").strip().lower()
    if s in {"0", "no", "false", "factual", "faithful", "non-hallucination", "non-hallucinated", "consistent"}:
        return 0
    return 1


def load_vietps_records(csv_path: Path) -> list[dict[str, Any]]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"Empty CSV header in {csv_path}")
        col_map = {c.lower().strip(): c for c in reader.fieldnames}

        # Format 1: Official VietPS-Hallu paired format (`cauHoi`, `cauTraLoi`, `cauTraLoiAoGiac`)
        if "cautraloi" in col_map and "cautraloiaogiac" in col_map:
            q_col = col_map.get("cauhoi")
            ans_col = col_map["cautraloi"]
            hal_col = col_map["cautraloiaogiac"]
            records: list[dict[str, Any]] = []
            for row in reader:
                ctx = (row.get(ans_col) or "").strip()
                hal = (row.get(hal_col) or "").strip()
                prm = (row.get(q_col) or "").strip() if q_col else ""
                if not ctx or not hal:
                    continue
                # Pair -> 2 samples: faithful (0) and hallucinated (1)
                records.append({"context": ctx, "prompt": prm, "response": ctx, "y_true": 0})
                records.append({"context": ctx, "prompt": prm, "response": hal, "y_true": 1})
            return records

        # Format 2: Flat format (`context`, `prompt`, `response`, `label`)
        ctx_col = col_map.get("context") or col_map.get("passage") or col_map.get("document")
        prm_col = col_map.get("prompt") or col_map.get("question") or col_map.get("query")
        rsp_col = col_map.get("response") or col_map.get("answer") or col_map.get("generation")
        lbl_col = col_map.get("label") or col_map.get("hallucination") or col_map.get("is_hallucinated")
        if not all([ctx_col, rsp_col, lbl_col]):
            raise ValueError(f"Unsupported VietPS-Hallu columns: {reader.fieldnames}")

        records = []
        for row in reader:
            ctx = (row.get(ctx_col) or "").strip()
            rsp = (row.get(rsp_col) or "").strip()
            if not ctx or not rsp:
                continue
            records.append(
                {
                    "context": ctx,
                    "prompt": (row.get(prm_col) or "").strip() if prm_col else "",
                    "response": rsp,
                    "y_true": _map_vietps_truth(row.get(lbl_col)),
                }
            )
    return records


def eval_b0_fast(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Run frozen B0 TF-IDF+SVM checkpoint directly on all samples (fast pure CPU)."""
    import joblib
    import pandas as pd
    from src.data.preprocess import LABELS as PRE_LABELS, build_model_text

    y_true = [int(r["y_true"]) for r in records]
    t0 = time.perf_counter()
    pipe = joblib.load(ROOT / "outputs" / "models" / "b0_tfidf_svm" / "model.joblib")
    classes = list(pipe.named_steps["clf"].classes_)
    col_order = [classes.index(lbl) for lbl in PRE_LABELS]
    df = pd.DataFrame(
        {
            "context": [r["context"] for r in records],
            "prompt": [r["prompt"] for r in records],
            "response": [r["response"] for r in records],
        }
    )
    probs = pipe.predict_proba(build_model_text(df))[:, col_order]
    pred_3cls = [PRE_LABELS[int(i)] for i in probs.argmax(axis=1)]
    y_pred = [0 if lbl == "no" else 1 for lbl in pred_3cls]
    elapsed_sec = time.perf_counter() - t0
    return {
        "model_id": "b0_tfidf_svm",
        "n_evaluated": len(y_true),
        "binary_macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "hallucination_f1": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "hallucination_precision": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "hallucination_recall": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "confusion_matrix_2x2": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
        "labels_order": ["NON-HALLUCINATION", "HALLUCINATION"],
        "avg_latency_ms": round((elapsed_sec * 1000.0) / max(1, len(y_true)), 2),
        "total_eval_sec": round(elapsed_sec, 2),
    }


def eval_b1_direct(records: list[dict[str, Any]], device: str, batch_size: int = 16) -> dict[str, Any]:
    """Run frozen B1 XLM-R checkpoint directly with strict truncation=True, max_length=512."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    ckpt = ROOT / "outputs" / "models" / "b1_xlmr" / "best"
    y_true = [int(r["y_true"]) for r in records]
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(str(ckpt))
    model = AutoModelForSequenceClassification.from_pretrained(str(ckpt))
    model.to(device)
    model.eval()

    y_pred: list[int] = []
    with torch.no_grad():
        for start in range(0, len(records), batch_size):
            chunk = records[start : start + batch_size]
            first = [r["context"] for r in chunk]
            second = [
                f"{r['prompt']}\n{r['response']}" if r["prompt"] else r["response"]
                for r in chunk
            ]
            enc = tokenizer(
                first,
                second,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(device)
            logits = model(**enc).logits
            preds = torch.argmax(logits, dim=-1).cpu().tolist()
            # label_map: 0=no, 1=intrinsic, 2=extrinsic -> binary: 0 if no else 1
            for p in preds:
                y_pred.append(0 if int(p) == 0 else 1)

    del model
    if device == "cuda":
        torch.cuda.empty_cache()

    elapsed_sec = time.perf_counter() - t0
    return {
        "model_id": "b1_xlmr",
        "n_evaluated": len(y_true),
        "binary_macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "hallucination_f1": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "hallucination_precision": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "hallucination_recall": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "confusion_matrix_2x2": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
        "labels_order": ["NON-HALLUCINATION", "HALLUCINATION"],
        "avg_latency_ms": round((elapsed_sec * 1000.0) / max(1, len(y_true)), 2),
        "total_eval_sec": round(elapsed_sec, 2),
    }


def eval_model_on_records(
    svc: HallucinationService,
    model_id: str,
    records: list[dict[str, Any]],
    batch_size: int = 32,
) -> dict[str, Any]:
    y_true = [int(r["y_true"]) for r in records]
    y_pred: list[int] = []
    t0 = time.perf_counter()
    for start in range(0, len(records), batch_size):
        chunk = records[start : start + batch_size]
        items = [{"context": r["context"], "prompt": r["prompt"], "response": r["response"]} for r in chunk]
        outs = svc.verify_batch(items, model_id=model_id)
        for o in outs:
            lbl = str(o.get("label") or "no").strip().lower()
            y_pred.append(0 if lbl == "no" else 1)
    elapsed_sec = time.perf_counter() - t0

    return {
        "model_id": model_id,
        "n_evaluated": len(y_true),
        "binary_macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "hallucination_f1": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "hallucination_precision": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "hallucination_recall": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "confusion_matrix_2x2": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
        "labels_order": ["NON-HALLUCINATION", "HALLUCINATION"],
        "avg_latency_ms": round((elapsed_sec * 1000.0) / max(1, len(y_true)), 2),
        "total_eval_sec": round(elapsed_sec, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="RQ4 Zero-Tuning Evaluation on VietPS-Hallu.")
    parser.add_argument(
        "--vietps-csv",
        type=Path,
        default=ROOT / "data" / "external_vietps" / "postgenerate_gpt.csv",
    )
    parser.add_argument(
        "--out-path",
        type=Path,
        default=ROOT / "experiments" / "external_vietps_report.json",
    )
    parser.add_argument("--cpu-subset-n", type=int, default=40)
    parser.add_argument("--gpu-subset-n", type=int, default=1000)
    args = parser.parse_args()

    if not args.vietps_csv.exists():
        report = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "status": "dataset_not_found",
            "expected_path": str(args.vietps_csv.relative_to(ROOT)).replace("\\", "/"),
            "reason": (
                "Không tìm thấy tệp dữ liệu cục bộ và không thể tự tải từ GitHub "
                "(fabyanbui/Public-Sector-Application hoặc fabyanbui/se-qa-vietps không phản hồi tệp postgenerate_gpt.csv)."
            ),
            "instructions": (
                "Đặt tệp VietPS-Hallu `postgenerate_gpt.csv` (cột context, prompt/question, response/answer, label) "
                "vào `data/external_vietps/postgenerate_gpt.csv` rồi chạy: "
                "`.\\.venv\\Scripts\\python.exe scripts\\eval_external_vietps.py`."
            ),
        }
        args.out_path.parent.mkdir(parents=True, exist_ok=True)
        args.out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return

    import torch

    cuda_avail = bool(torch.cuda.is_available())
    device = "cuda" if cuda_avail else "cpu"
    all_records = load_vietps_records(args.vietps_csv)
    svc = HallucinationService()

    target_n = args.gpu_subset_n if cuda_avail else args.cpu_subset_n
    eval_records_heavy = all_records
    subset_used = False
    if target_n > 0 and len(all_records) > target_n:
        y_all = np.array([r["y_true"] for r in all_records])
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=target_n, random_state=42)
        _, sub_idx = next(splitter.split(np.zeros(len(y_all)), y_all))
        eval_records_heavy = [all_records[int(i)] for i in sorted(sub_idx)]
        subset_used = True

    results_by_model: dict[str, Any] = {}
    results_by_model["b0_tfidf_svm"] = eval_b0_fast(all_records)
    print(f"[b0_tfidf_svm] {results_by_model['b0_tfidf_svm']}", flush=True)

    results_by_model["b1_xlmr"] = eval_b1_direct(
        eval_records_heavy, device=device, batch_size=16 if cuda_avail else 8
    )
    print(f"[b1_xlmr] {results_by_model['b1_xlmr']}", flush=True)

    results_by_model["b2_evidence"] = eval_model_on_records(
        svc, "b2_evidence", eval_records_heavy, batch_size=16 if cuda_avail else 8
    )
    print(f"[b2_evidence] {results_by_model['b2_evidence']}", flush=True)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": "completed",
        "protocol": "RQ4_zero_tuning_binary_mapping (no -> NON-HALLUCINATION; intrinsic+extrinsic -> HALLUCINATION)",
        "dataset": str(args.vietps_csv.relative_to(ROOT)).replace("\\", "/"),
        "n_total_dataset": len(all_records),
        "device_used": device,
        "stratified_subset_used": subset_used,
        "subset_size_b1_b2": len(eval_records_heavy),
        "subset_seed": 42 if subset_used else None,
        "models": results_by_model,
    }
    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    args.out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved RQ4 VietPS-Hallu report to {args.out_path}")


if __name__ == "__main__":
    main()
