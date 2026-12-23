"""Gate 1 EDA Runner: Label balance, length percentiles, duplicates, and P0 passage overlap audit."""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.preprocess import LABELS, clean_dataframe


def _length_stats(series: pd.Series) -> dict[str, float]:
    word_lens = series.fillna("").astype(str).map(lambda s: len(s.split())).to_numpy(dtype=float)
    char_lens = series.fillna("").astype(str).map(len).to_numpy(dtype=float)
    return {
        "word_mean": round(float(np.mean(word_lens)), 2),
        "word_median": round(float(np.median(word_lens)), 2),
        "word_p90": round(float(np.percentile(word_lens, 90)), 2),
        "word_p95": round(float(np.percentile(word_lens, 95)), 2),
        "word_max": float(np.max(word_lens)),
        "char_mean": round(float(np.mean(char_lens)), 2),
        "char_p95": round(float(np.percentile(char_lens, 95)), 2),
        "char_max": float(np.max(char_lens)),
    }


def run_eda(
    train_csv: Path = Path("data/raw/vihallu-train.csv"),
    test_csv: Path = Path("data/raw/vihallu-public-test.csv"),
    splits_dir: Path = Path("data/splits"),
    out_dir: Path = Path("experiments"),
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tr = clean_dataframe(pd.read_csv(train_csv), require_label=True)
    te = clean_dataframe(pd.read_csv(test_csv), require_label=False)

    exact_dup_triplets = int(tr.duplicated(subset=["context", "prompt", "response"]).sum())
    exact_dup_ctx = int(len(tr) - tr["context_hash"].nunique())
    tr_te_ctx_overlap = int(len(set(tr["context_hash"]) & set(te["context_hash"])))

    split_audit_path = splits_dir / "split_audit_report.json"
    split_audit = (
        json.loads(split_audit_path.read_text(encoding="utf-8"))
        if split_audit_path.exists()
        else None
    )

    label_counts = {lbl: int((tr["label"] == lbl).sum()) for lbl in LABELS}
    label_ratios = {lbl: round(cnt / max(1, len(tr)), 4) for lbl, cnt in label_counts.items()}

    # Long context proportion (> 256 words ~ PhoBERT limit, > 512 words ~ XLM-R limit)
    ctx_word_lens = tr["context"].map(lambda s: len(s.split()))
    long_ctx_gt_200 = round(float((ctx_word_lens > 200).mean()), 4)
    long_ctx_gt_400 = round(float((ctx_word_lens > 400).mean()), 4)

    report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "train_rows": int(len(tr)),
        "public_test_rows": int(len(te)),
        "label_counts": label_counts,
        "label_ratios": label_ratios,
        "duplicates": {
            "exact_triplet_duplicates": exact_dup_triplets,
            "unique_context_hashes": int(tr["context_hash"].nunique()),
            "repeated_context_rows": exact_dup_ctx,
            "avg_samples_per_context": round(len(tr) / max(1, tr["context_hash"].nunique()), 3),
            "train_public_test_context_overlap": tr_te_ctx_overlap,
        },
        "lengths": {
            "context": _length_stats(tr["context"]),
            "prompt": _length_stats(tr["prompt"]),
            "response": _length_stats(tr["response"]),
            "context_gt_200_words_ratio": long_ctx_gt_200,
            "context_gt_400_words_ratio": long_ctx_gt_400,
        },
        "p0_vs_p1_overlap": {
            "p0_val_passage_leakage_rate": (
                split_audit["P0_random_stratified_85_15"]["val_passage_leakage_rate"]
                if split_audit
                else None
            ),
            "p0_overlap_passages": (
                split_audit["P0_random_stratified_85_15"]["overlap_passages"]
                if split_audit
                else None
            ),
            "p1_overlap_total": (
                split_audit["P1_passage_disjoint_70_15_15"]["overlap_total"]
                if split_audit
                else None
            ),
        },
    }

    (out_dir / "eda_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ViHallu EDA & passage overlap statistics.")
    parser.add_argument("--train-csv", type=Path, default=Path("data/raw/vihallu-train.csv"))
    parser.add_argument("--test-csv", type=Path, default=Path("data/raw/vihallu-public-test.csv"))
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--out-dir", type=Path, default=Path("experiments"))
    args = parser.parse_args()

    rep = run_eda(args.train_csv, args.test_csv, args.splits_dir, args.out_dir)
    print(
        f"[EDA] Train={rep['train_rows']} | Unique passages={rep['duplicates']['unique_context_hashes']} | "
        f"Exact triplet dups={rep['duplicates']['exact_triplet_duplicates']} | "
        f"P0 leakage={rep['p0_vs_p1_overlap']['p0_val_passage_leakage_rate']} | "
        f"P1 overlap={rep['p0_vs_p1_overlap']['p1_overlap_total']}"
    )


if __name__ == "__main__":
    main()
