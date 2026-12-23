"""Gate 5 Structured Error Analysis exporting the 5 canonical ViHallu error buckets.

Buckets:
1. `INTRINSIC->NO` (Missed contradiction — highest business risk)
2. `EXTRINSIC->NO` (Missed unsupported fabrication)
3. `NO->EXTRINSIC` (False positive over-flagging faithful response)
4. `INTRINSIC<->EXTRINSIC` (Hallucination subtype confusion)
5. `Context_dai` (Misclassified samples with long contexts >= P75 word length)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def categorize_error(true_label: str, pred_label: str, context_words: int, long_ctx_threshold: int) -> list[str]:
    t = str(true_label).strip().lower()
    p = str(pred_label).strip().lower()
    if t == p:
        return []

    buckets: list[str] = []
    if t == "intrinsic" and p == "no":
        buckets.append("INTRINSIC->NO")
    elif t == "extrinsic" and p == "no":
        buckets.append("EXTRINSIC->NO")
    elif t == "no" and p == "extrinsic":
        buckets.append("NO->EXTRINSIC")
    elif (t == "intrinsic" and p == "extrinsic") or (t == "extrinsic" and p == "intrinsic"):
        buckets.append("INTRINSIC<->EXTRINSIC")
    else:
        buckets.append(f"{t.upper()}->{p.upper()}")

    if context_words >= long_ctx_threshold:
        buckets.append("Context_dai")
    return buckets


def run_error_analysis(
    predictions_csv: Path,
    out_dir: Path = Path("experiments/error_analysis"),
    *,
    top_k_per_bucket: int = 20,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(predictions_csv)
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df["predicted_label"] = df["predicted_label"].astype(str).str.strip().str.lower()
    df["context_words"] = df["context"].fillna("").astype(str).map(lambda s: len(s.split()))
    long_threshold = int(np.percentile(df["context_words"].to_numpy(), 75))

    errors_df = df[df["label"] != df["predicted_label"]].copy()
    errors_df["error_buckets"] = errors_df.apply(
        lambda row: "|".join(
            categorize_error(row["label"], row["predicted_label"], int(row["context_words"]), long_threshold)
        ),
        axis=1,
    )

    canonical_buckets = [
        "INTRINSIC->NO",
        "EXTRINSIC->NO",
        "NO->EXTRINSIC",
        "INTRINSIC<->EXTRINSIC",
        "Context_dai",
    ]
    bucket_counts: dict[str, int] = {}
    sampled_rows: list[pd.DataFrame] = []

    for bucket in canonical_buckets:
        sub = errors_df[errors_df["error_buckets"].str.contains(bucket, regex=False)].copy()
        bucket_counts[bucket] = int(len(sub))
        if len(sub) > 0:
            sub["primary_bucket"] = bucket
            sub["nguyen_nhan_goc"] = ""
            sub["de_xuat_cai_thien"] = ""
            sampled_rows.append(sub.head(top_k_per_bucket))

    if sampled_rows:
        sheet = pd.concat(sampled_rows, ignore_index=True)
        sheet.to_csv(out_dir / "error_analysis_sheet.csv", index=False, encoding="utf-8-sig")

    summary: dict[str, Any] = {
        "source_predictions": str(predictions_csv).replace("\\", "/"),
        "total_samples": int(len(df)),
        "total_errors": int(len(errors_df)),
        "error_rate": round(len(errors_df) / max(1, len(df)), 4),
        "long_context_word_threshold_p75": long_threshold,
        "bucket_counts": bucket_counts,
    }
    (out_dir / "error_analysis_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Export 5-bucket structured error analysis sheet.")
    parser.add_argument(
        "--predictions-csv",
        type=Path,
        default=Path("outputs/models/b0_tfidf_svm/p1_test_predictions.csv"),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("experiments/error_analysis"))
    args = parser.parse_args()

    res = run_error_analysis(args.predictions_csv, args.out_dir)
    print(f"[ErrorAnalysis] errors={res['total_errors']}/{res['total_samples']} | buckets={res['bucket_counts']}")


if __name__ == "__main__":
    main()
