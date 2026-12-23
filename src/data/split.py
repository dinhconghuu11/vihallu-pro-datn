"""Freeze P0 (random stratified 85/15) and P1 (passage-disjoint 70/15/15) splits.

P1 enforces `overlap == 0` on `context_hash` across train, dev, and test while
preserving class stratification as tightly as possible at the passage-group level.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.data.preprocess import LABELS, clean_dataframe


def _class_dist(df: pd.DataFrame) -> dict[str, Any]:
    counts = Counter(df["label"].astype(str).tolist())
    total = max(1, len(df))
    return {
        "counts": {lbl: int(counts.get(lbl, 0)) for lbl in LABELS},
        "ratios": {lbl: round(counts.get(lbl, 0) / total, 4) for lbl in LABELS},
    }


def _assign_passage_disjoint_splits(
    df: pd.DataFrame,
    *,
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Greedy stratified group assignment by `context_hash` ensuring zero passage overlap."""
    rng = np.random.default_rng(seed)
    split_names = ("train", "dev", "test")
    total_rows = len(df)
    total_label_counts = {lbl: int((df["label"] == lbl).sum()) for lbl in LABELS}

    targets = {
        name: {
            "total": total_rows * r,
            "labels": {lbl: total_label_counts[lbl] * r for lbl in LABELS},
        }
        for name, r in zip(split_names, ratios)
    }

    # Build passage groups
    groups: list[tuple[str, int, dict[str, int], float]] = []
    for ctx_hash, grp in df.groupby("context_hash", sort=True):
        lbl_cnt = Counter(grp["label"].tolist())
        groups.append(
            (
                str(ctx_hash),
                len(grp),
                {lbl: int(lbl_cnt.get(lbl, 0)) for lbl in LABELS},
                float(rng.random()),
            )
        )

    # Sort descending by group size, deterministic random tie-break
    groups.sort(key=lambda item: (-item[1], item[3]))

    assigned_hashes: dict[str, set[str]] = {name: set() for name in split_names}
    current_totals: dict[str, int] = {name: 0 for name in split_names}
    current_labels: dict[str, dict[str, int]] = {
        name: {lbl: 0 for lbl in LABELS} for name in split_names
    }

    for ctx_hash, g_size, g_labels, _ in groups:
        best_split = "train"
        best_score = float("inf")
        for name in split_names:
            t_total = max(1.0, targets[name]["total"])
            proj_fill = (current_totals[name] + g_size) / t_total

            # Minimize max projected fill ratio across total & per-class targets so splits stay at 70/15/15
            cls_fills = [
                (current_labels[name][lbl] + g_labels[lbl]) / max(1.0, targets[name]["labels"][lbl])
                for lbl in LABELS
                if g_labels[lbl] > 0
            ]
            mean_cls_fill = sum(cls_fills) / len(cls_fills) if cls_fills else proj_fill
            overshoot = max(0.0, proj_fill - 1.0) * 5.0
            score = 0.60 * proj_fill + 0.40 * mean_cls_fill + overshoot
            if score < best_score:
                best_score = score
                best_split = name

        assigned_hashes[best_split].add(ctx_hash)
        current_totals[best_split] += g_size
        for lbl in LABELS:
            current_labels[best_split][lbl] += g_labels[lbl]

    p1_train = df[df["context_hash"].isin(assigned_hashes["train"])].reset_index(drop=True)
    p1_dev = df[df["context_hash"].isin(assigned_hashes["dev"])].reset_index(drop=True)
    p1_test = df[df["context_hash"].isin(assigned_hashes["test"])].reset_index(drop=True)

    # Hard anti-leakage assertion: ZERO passage overlap across P1 splits
    h_tr = set(p1_train["context_hash"])
    h_dv = set(p1_dev["context_hash"])
    h_te = set(p1_test["context_hash"])
    assert len(h_tr & h_dv) == 0, f"P1 leakage train∩dev: {len(h_tr & h_dv)}"
    assert len(h_tr & h_te) == 0, f"P1 leakage train∩test: {len(h_tr & h_te)}"
    assert len(h_dv & h_te) == 0, f"P1 leakage dev∩test: {len(h_dv & h_te)}"
    assert len(p1_train) + len(p1_dev) + len(p1_test) == len(df), "Row count mismatch in P1!"

    return p1_train, p1_dev, p1_test


def run_split(
    train_csv: Path,
    splits_dir: Path,
    processed_dir: Path,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    splits_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_csv(train_csv)
    df = clean_dataframe(raw_df, require_label=True)
    df.to_csv(processed_dir / "vihallu_train_clean.csv", index=False, encoding="utf-8-sig")

    # 1. P0: Random Stratified 85/15 (exact match to DSC_2025 benchmark)
    p0_train, p0_val = train_test_split(
        df,
        test_size=0.15,
        random_state=seed,
        stratify=df["label"],
    )
    p0_train = p0_train.reset_index(drop=True)
    p0_val = p0_val.reset_index(drop=True)
    p0_train.to_csv(splits_dir / "p0_train.csv", index=False, encoding="utf-8-sig")
    p0_val.to_csv(splits_dir / "p0_val.csv", index=False, encoding="utf-8-sig")

    p0_tr_hashes = set(p0_train["context_hash"])
    p0_val_hashes = set(p0_val["context_hash"])
    p0_overlap_hashes = p0_tr_hashes & p0_val_hashes
    p0_leaked_val_rows = int(p0_val["context_hash"].isin(p0_tr_hashes).sum())

    # 2. P1: Passage-Disjoint 70/15/15 (overlap == 0)
    p1_train, p1_dev, p1_test = _assign_passage_disjoint_splits(
        df, ratios=(0.70, 0.15, 0.15), seed=seed
    )
    p1_train.to_csv(splits_dir / "p1_train.csv", index=False, encoding="utf-8-sig")
    p1_dev.to_csv(splits_dir / "p1_dev.csv", index=False, encoding="utf-8-sig")
    p1_test.to_csv(splits_dir / "p1_test.csv", index=False, encoding="utf-8-sig")

    p1_tr_h = set(p1_train["context_hash"])
    p1_dv_h = set(p1_dev["context_hash"])
    p1_te_h = set(p1_test["context_hash"])

    report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_file": str(train_csv),
        "seed": seed,
        "dataset_summary": {
            "total_rows": int(len(df)),
            "unique_passages": int(df["context_hash"].nunique()),
            "avg_samples_per_passage": round(len(df) / max(1, df["context_hash"].nunique()), 3),
            "class_distribution": _class_dist(df),
        },
        "P0_random_stratified_85_15": {
            "train_rows": int(len(p0_train)),
            "val_rows": int(len(p0_val)),
            "train_unique_passages": int(len(p0_tr_hashes)),
            "val_unique_passages": int(len(p0_val_hashes)),
            "overlap_passages": int(len(p0_overlap_hashes)),
            "val_rows_with_seen_passage": p0_leaked_val_rows,
            "val_passage_leakage_rate": round(p0_leaked_val_rows / max(1, len(p0_val)), 4),
            "train_distribution": _class_dist(p0_train),
            "val_distribution": _class_dist(p0_val),
        },
        "P1_passage_disjoint_70_15_15": {
            "train_rows": int(len(p1_train)),
            "dev_rows": int(len(p1_dev)),
            "test_rows": int(len(p1_test)),
            "train_unique_passages": int(len(p1_tr_h)),
            "dev_unique_passages": int(len(p1_dv_h)),
            "test_unique_passages": int(len(p1_te_h)),
            "overlap_train_dev": int(len(p1_tr_h & p1_dv_h)),
            "overlap_train_test": int(len(p1_tr_h & p1_te_h)),
            "overlap_dev_test": int(len(p1_dv_h & p1_te_h)),
            "overlap_total": int(len(p1_tr_h & p1_dv_h) + len(p1_tr_h & p1_te_h) + len(p1_dv_h & p1_te_h)),
            "zero_overlap_verified": True,
            "train_distribution": _class_dist(p1_train),
            "dev_distribution": _class_dist(p1_dev),
            "test_distribution": _class_dist(p1_test),
        },
    }

    report_path = splits_dir / "split_audit_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze P0 & P1 ViHallu splits with overlap audit.")
    parser.add_argument("--train-csv", type=Path, default=Path("data/raw/vihallu-train.csv"))
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    report = run_split(args.train_csv, args.splits_dir, args.processed_dir, seed=args.seed)
    p0 = report["P0_random_stratified_85_15"]
    p1 = report["P1_passage_disjoint_70_15_15"]
    print(
        f"[Split] Total={report['dataset_summary']['total_rows']} rows | "
        f"Unique passages={report['dataset_summary']['unique_passages']}"
    )
    print(
        f"[P0] train={p0['train_rows']} val={p0['val_rows']} | "
        f"overlap_passages={p0['overlap_passages']} "
        f"(val leakage={p0['val_passage_leakage_rate'] * 100:.1f}%)"
    )
    print(
        f"[P1] train={p1['train_rows']} dev={p1['dev_rows']} test={p1['test_rows']} | "
        f"overlap_total={p1['overlap_total']} (zero_overlap_verified={p1['zero_overlap_verified']})"
    )


if __name__ == "__main__":
    main()
