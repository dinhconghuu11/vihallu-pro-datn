"""B0 Baseline: TF-IDF (word 1-2 + char 3-5) + Calibrated LinearSVC (CPU-only).

Produces real calibrated 3-class probabilities (`no`, `intrinsic`, `extrinsic`),
evaluates on both P0 (85/15 random stratified) and P1 (70/15/15 passage-disjoint),
measures real inference latency & model size, persists checkpoints under
`outputs/models/b0_tfidf_svm/`, and updates `experiments/model_comparison.json`.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from src.data.dataset import load_split_dataframes
from src.data.preprocess import ID2LABEL, LABEL2ID, LABELS, build_model_text, clean_dataframe
from src.evaluation.metrics import compute_classification_metrics, format_classification_report


def build_b0_pipeline(cfg: dict[str, Any]) -> Pipeline:
    word_vec = TfidfVectorizer(
        analyzer="word",
        ngram_range=tuple(cfg.get("word_ngram_range", [1, 2])),
        max_features=cfg.get("word_max_features", 60000),
        min_df=int(cfg.get("min_df", 2)),
        max_df=float(cfg.get("max_df", 0.9)),
        sublinear_tf=bool(cfg.get("sublinear_tf", True)),
        dtype=np.float32,
    )
    char_vec = TfidfVectorizer(
        analyzer="char",
        ngram_range=tuple(cfg.get("char_ngram_range", [3, 5])),
        max_features=cfg.get("char_max_features", 100000),
        min_df=int(cfg.get("min_df", 2)),
        max_df=float(cfg.get("max_df", 0.9)),
        sublinear_tf=bool(cfg.get("sublinear_tf", True)),
        dtype=np.float32,
    )
    features = FeatureUnion([("word", word_vec), ("char", char_vec)])
    base_svm = LinearSVC(
        C=float(cfg.get("C", 1.0)),
        class_weight=cfg.get("class_weight", "balanced"),
        random_state=int(cfg.get("seed", 42)),
    )
    calibrated = CalibratedClassifierCV(
        estimator=base_svm,
        method=str(cfg.get("calibration_method", "sigmoid")),
        cv=int(cfg.get("calibration_cv", 5)),
    )
    return Pipeline([("tfidf", features), ("clf", calibrated)])


def _align_probs(pipe: Pipeline, probs: np.ndarray) -> np.ndarray:
    """Reorder columns of `predict_proba` to canonical order `['no', 'intrinsic', 'extrinsic']`."""
    classes = list(pipe.named_steps["clf"].classes_)
    col_order = [classes.index(lbl) for lbl in LABELS]
    return probs[:, col_order]


def _measure_latency_ms(pipe: Pipeline, texts: list[str], n_samples: int = 200) -> float:
    subset = texts[: min(n_samples, len(texts))]
    if not subset:
        return 0.0
    # Warm up
    _ = pipe.predict_proba(subset[:5])
    t0 = time.perf_counter()
    for text in subset:
        pipe.predict_proba([text])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return round(elapsed_ms / len(subset), 3)


def _dir_size_mb(path: Path) -> float:
    if path.is_file():
        return round(path.stat().st_size / (1024 * 1024), 3)
    total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return round(total / (1024 * 1024), 3)


def train_and_evaluate_b0(
    cfg_path: Path = Path("configs/b0_tfidf.json"),
    splits_dir: Path = Path("data/splits"),
    raw_train_csv: Path = Path("data/raw/vihallu-train.csv"),
    raw_test_csv: Path = Path("data/raw/vihallu-public-test.csv"),
    gate0_dir: Path = Path("outputs/gate0"),
    experiments_dir: Path = Path("experiments"),
) -> dict[str, Any]:
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    model_dir = Path(cfg.get("output_dir", "outputs/models/b0_tfidf_svm"))
    model_dir.mkdir(parents=True, exist_ok=True)
    gate0_dir.mkdir(parents=True, exist_ok=True)
    experiments_dir.mkdir(parents=True, exist_ok=True)

    run_logs: list[str] = []
    t_start = time.perf_counter()
    run_logs.append(f"[{datetime.now(timezone.utc).isoformat()}] Starting B0 TF-IDF + Calibrated LinearSVC training (CPU-only)")

    # --- 1. Evaluate on P0 (Random Stratified 85/15) ---
    p0 = load_split_dataframes("P0", splits_dir)
    X_p0_tr = build_model_text(p0["train"])
    y_p0_tr = p0["train"]["label"].astype(str)
    X_p0_val = build_model_text(p0["val"])
    y_p0_val = p0["val"]["label"].astype(str)

    pipe_p0 = build_b0_pipeline(cfg)
    t0 = time.perf_counter()
    pipe_p0.fit(X_p0_tr, y_p0_tr)
    p0_fit_sec = round(time.perf_counter() - t0, 2)
    p0_probs = _align_probs(pipe_p0, pipe_p0.predict_proba(X_p0_val))
    p0_preds = [LABELS[i] for i in p0_probs.argmax(axis=1)]
    p0_metrics = compute_classification_metrics(y_p0_val.tolist(), p0_preds, probs=p0_probs)
    p0_report_txt = format_classification_report(y_p0_val.tolist(), p0_preds)
    run_logs.append(
        f"[P0 85/15] fit={p0_fit_sec}s | val Macro-F1={p0_metrics['macro_f1']:.4f} | "
        f"Acc={p0_metrics['accuracy']:.4f} | per_class={p0_metrics['per_class_f1']}"
    )

    # Save P0 validation predictions for error analysis
    p0_val_preds_df = p0["val"][["id", "context", "prompt", "response", "label", "context_hash"]].copy()
    p0_val_preds_df["predicted_label"] = p0_preds
    p0_val_preds_df["prob_no"] = np.round(p0_probs[:, 0], 4)
    p0_val_preds_df["prob_intrinsic"] = np.round(p0_probs[:, 1], 4)
    p0_val_preds_df["prob_extrinsic"] = np.round(p0_probs[:, 2], 4)
    p0_val_preds_df.to_csv(model_dir / "p0_val_predictions.csv", index=False, encoding="utf-8-sig")

    # --- 2. Evaluate on P1 (Passage-Disjoint 70/15/15, overlap == 0) ---
    p1 = load_split_dataframes("P1", splits_dir)
    X_p1_tr = build_model_text(p1["train"])
    y_p1_tr = p1["train"]["label"].astype(str)
    X_p1_dev = build_model_text(p1["dev"])
    y_p1_dev = p1["dev"]["label"].astype(str)
    X_p1_test = build_model_text(p1["test"])
    y_p1_test = p1["test"]["label"].astype(str)

    pipe_p1 = build_b0_pipeline(cfg)
    t1 = time.perf_counter()
    pipe_p1.fit(X_p1_tr, y_p1_tr)
    p1_fit_sec = round(time.perf_counter() - t1, 2)

    p1_dev_probs = _align_probs(pipe_p1, pipe_p1.predict_proba(X_p1_dev))
    p1_dev_preds = [LABELS[i] for i in p1_dev_probs.argmax(axis=1)]
    p1_dev_metrics = compute_classification_metrics(y_p1_dev.tolist(), p1_dev_preds, probs=p1_dev_probs)

    p1_test_probs = _align_probs(pipe_p1, pipe_p1.predict_proba(X_p1_test))
    p1_test_preds = [LABELS[i] for i in p1_test_probs.argmax(axis=1)]
    p1_test_metrics = compute_classification_metrics(y_p1_test.tolist(), p1_test_preds, probs=p1_test_probs)
    p1_test_report_txt = format_classification_report(y_p1_test.tolist(), p1_test_preds)

    latency_ms = _measure_latency_ms(pipe_p1, X_p1_test.tolist(), n_samples=100)
    run_logs.append(
        f"[P1 70/15/15] fit={p1_fit_sec}s | dev Macro-F1={p1_dev_metrics['macro_f1']:.4f} | "
        f"test Macro-F1={p1_test_metrics['macro_f1']:.4f} | test Acc={p1_test_metrics['accuracy']:.4f} | "
        f"latency={latency_ms} ms/sample"
    )

    # Save P1 test predictions for Gate 5 Error Analysis
    p1_test_preds_df = p1["test"][["id", "context", "prompt", "response", "label", "context_hash"]].copy()
    p1_test_preds_df["predicted_label"] = p1_test_preds
    p1_test_preds_df["prob_no"] = np.round(p1_test_probs[:, 0], 4)
    p1_test_preds_df["prob_intrinsic"] = np.round(p1_test_probs[:, 1], 4)
    p1_test_preds_df["prob_extrinsic"] = np.round(p1_test_probs[:, 2], 4)
    p1_test_preds_df.to_csv(model_dir / "p1_test_predictions.csv", index=False, encoding="utf-8-sig")

    # Save P1 checkpoint as production/serving model (`model.joblib`) + metadata
    model_path = model_dir / "model.joblib"
    joblib.dump(pipe_p1, model_path, compress=3)
    model_size_mb = _dir_size_mb(model_path)

    (model_dir / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    (model_dir / "label_map.json").write_text(
        json.dumps({"labels": list(LABELS), "label2id": LABEL2ID, "id2label": ID2LABEL}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # --- 3. Train on full train set for official public-test submission ---
    full_df = clean_dataframe(pd.read_csv(raw_train_csv), require_label=True)
    pipe_full = build_b0_pipeline(cfg)
    pipe_full.fit(build_model_text(full_df), full_df["label"].astype(str))
    test_df = clean_dataframe(pd.read_csv(raw_test_csv), require_label=False)
    test_probs = _align_probs(pipe_full, pipe_full.predict_proba(build_model_text(test_df)))
    test_preds = [LABELS[i] for i in test_probs.argmax(axis=1)]
    submission_path = gate0_dir / "05_submission_tfidf.csv"
    pd.DataFrame({"id": test_df["id"], "label": test_preds}).to_csv(submission_path, index=False, encoding="utf-8")
    run_logs.append(f"[Submission] Wrote {len(test_preds)} predictions to {submission_path}")

    # --- 4. Write Gate 0 Artifacts ---
    # 01_environment.txt
    env_lines = [
        f"Timestamp: {datetime.now(timezone.utc).isoformat()}",
        f"OS: {platform.platform()}",
        f"Python: {sys.version}",
        f"Processor: {platform.processor()}",
        "Device: CPU-only (Stage 1 local workstation)",
    ]
    for pkg in ("numpy", "pandas", "scipy", "sklearn", "joblib", "fastapi", "pydantic"):
        try:
            mod = __import__(pkg)
            env_lines.append(f"{pkg}=={getattr(mod, '__version__', 'installed')}")
        except Exception:
            env_lines.append(f"{pkg}==NOT_INSTALLED")
    (gate0_dir / "01_environment.txt").write_text("\n".join(env_lines) + "\n", encoding="utf-8")

    # 03_dataset_sample.csv (first 50 samples)
    full_df.head(50)[["id", "context", "prompt", "response", "label"]].to_csv(
        gate0_dir / "03_dataset_sample.csv", index=False, encoding="utf-8-sig"
    )

    # 90_samples_manual_reading.csv (30 no, 30 intrinsic, 30 extrinsic + note column)
    manual_parts = []
    for lbl in LABELS:
        part = full_df[full_df["label"] == lbl].sample(n=30, random_state=int(cfg.get("seed", 42)))
        manual_parts.append(part[["id", "context", "prompt", "response", "label"]])
    manual_df = pd.concat(manual_parts, ignore_index=True)
    manual_df["ghi_chu_doc_tay"] = ""
    manual_df["loai_ao_giac_quan_sat"] = ""
    manual_df.to_csv(gate0_dir / "90_samples_manual_reading.csv", index=False, encoding="utf-8-sig")

    # 04_val_report.txt
    val_report_full = (
        "=== ViHallu B0 Baseline (TF-IDF word 1-2 + char 3-5 + Calibrated LinearSVC) ===\n\n"
        f"--- P0 (Random Stratified 85/15, seed=42, n_val={p0_metrics['n_samples']}) ---\n"
        f"Macro-F1: {p0_metrics['macro_f1']:.4f} | Accuracy: {p0_metrics['accuracy']:.4f} | ECE: {p0_metrics['ece']:.4f}\n"
        f"Confusion Matrix [no, intrinsic, extrinsic]: {p0_metrics['confusion_matrix']}\n\n"
        f"{p0_report_txt}\n\n"
        f"--- P1 (Passage-Disjoint 70/15/15, overlap=0, n_test={p1_test_metrics['n_samples']}) ---\n"
        f"Dev  Macro-F1: {p1_dev_metrics['macro_f1']:.4f} | Dev  Accuracy: {p1_dev_metrics['accuracy']:.4f}\n"
        f"Test Macro-F1: {p1_test_metrics['macro_f1']:.4f} | Test Accuracy: {p1_test_metrics['accuracy']:.4f} | ECE: {p1_test_metrics['ece']:.4f}\n"
        f"Confusion Matrix [no, intrinsic, extrinsic]: {p1_test_metrics['confusion_matrix']}\n\n"
        f"{p1_test_report_txt}\n"
        f"Inference Latency (CPU): {latency_ms} ms/sample | Checkpoint Size: {model_size_mb} MB\n"
    )
    (gate0_dir / "04_val_report.txt").write_text(val_report_full, encoding="utf-8")

    total_sec = round(time.perf_counter() - t_start, 2)
    run_logs.append(f"[Done] Model saved to {model_path} ({model_size_mb} MB) in {total_sec}s")
    (gate0_dir / "02_run_log.txt").write_text("\n".join(run_logs) + "\n", encoding="utf-8")

    # 06_readme_baseline.md
    readme_md = f"""# Gate 0 — Báo cáo Chạy Tái Lập Baseline B0 (TF-IDF + Calibrated LinearSVC)

- **Nguồn chuẩn gốc (không chỉnh sửa):** `reference/DSC_2025` (`https://github.com/CherryNhu/DSC_2025`)
- **Dữ liệu:** `data/raw/vihallu-train.csv` ({len(full_df)} mẫu), `data/raw/vihallu-public-test.csv` ({len(test_df)} mẫu)
- **Kiến trúc B0:** `FeatureUnion(TF-IDF word 1-2, TF-IDF char 3-5)` + `CalibratedClassifierCV(LinearSVC(class_weight="balanced", random_state=42), method="sigmoid", cv=5)`
- **Thiết bị chạy:** Thuần CPU (không sử dụng GPU/CUDA).

## Kết quả đo thực tế

| Giao thức chia tập | Tập đánh giá | Macro-F1 | Accuracy | F1 (no) | F1 (intrinsic) | F1 (extrinsic) | ECE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **P0** (Random Stratified 85/15) | Val ({p0_metrics['n_samples']}) | **{p0_metrics['macro_f1']:.4f}** | {p0_metrics['accuracy']:.4f} | {p0_metrics['per_class_f1']['no']:.4f} | {p0_metrics['per_class_f1']['intrinsic']:.4f} | {p0_metrics['per_class_f1']['extrinsic']:.4f} | {p0_metrics['ece']:.4f} |
| **P1** (Passage-Disjoint 70/15/15, overlap=0) | Dev ({p1_dev_metrics['n_samples']}) | **{p1_dev_metrics['macro_f1']:.4f}** | {p1_dev_metrics['accuracy']:.4f} | {p1_dev_metrics['per_class_f1']['no']:.4f} | {p1_dev_metrics['per_class_f1']['intrinsic']:.4f} | {p1_dev_metrics['per_class_f1']['extrinsic']:.4f} | {p1_dev_metrics['ece']:.4f} |
| **P1** (Passage-Disjoint 70/15/15, overlap=0) | Test ({p1_test_metrics['n_samples']}) | **{p1_test_metrics['macro_f1']:.4f}** | {p1_test_metrics['accuracy']:.4f} | {p1_test_metrics['per_class_f1']['no']:.4f} | {p1_test_metrics['per_class_f1']['intrinsic']:.4f} | {p1_test_metrics['per_class_f1']['extrinsic']:.4f} | {p1_test_metrics['ece']:.4f} |

- **Độ trễ suy luận CPU:** `{latency_ms} ms/mẫu`
- **Kích thước checkpoint:** `{model_size_mb} MB` (`outputs/models/b0_tfidf_svm/model.joblib`)
- **Tệp nộp bài mẫu:** `outputs/gate0/05_submission_tfidf.csv` ({len(test_preds)} dòng dự đoán)
"""
    (gate0_dir / "06_readme_baseline.md").write_text(readme_md, encoding="utf-8")

    # Save metrics.json inside model dir
    summary = {
        "model_id": cfg["model_id"],
        "display_name": cfg["display_name"],
        "stage": "B0",
        "status": "ready",
        "checkpoint_path": str(model_path).replace("\\", "/"),
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "device": "cpu",
        "latency_ms": latency_ms,
        "model_size_mb": model_size_mb,
        "p0_val": p0_metrics,
        "p1_dev": p1_dev_metrics,
        "p1_test": p1_test_metrics,
    }
    (model_dir / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Update experiments/model_comparison.json (honest pending_training for B1/B2)
    update_model_comparison(experiments_dir / "model_comparison.json", summary)
    return summary


def update_model_comparison(comparison_path: Path, entry: dict[str, Any]) -> None:
    """Create or update `experiments/model_comparison.json` without fabricating scores."""
    if comparison_path.exists():
        data = json.loads(comparison_path.read_text(encoding="utf-8"))
    else:
        data = {
            "project": "ViHallu Enterprise v2.0 — ĐATN Hallucination Detection",
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "protocols": {
                "P0": "Random Stratified 85/15 (seed=42, benchmark DSC_2025)",
                "P1": "Passage-Disjoint 70/15/15 (seed=42, context_hash overlap == 0)",
            },
            "models": [
                {
                    "model_id": "b0_tfidf_svm",
                    "display_name": "B0 — TF-IDF (Word 1-2 + Char 3-5) + Calibrated LinearSVC",
                    "stage": "B0",
                    "status": "pending_training",
                    "device": "cpu",
                    "latency_ms": None,
                    "model_size_mb": None,
                    "p0_val": None,
                    "p1_dev": None,
                    "p1_test": None,
                    "notes": "Baseline nhẹ CPU, xác suất chuẩn hóa bằng Platt/Sigmoid Calibration.",
                },
                {
                    "model_id": "b1_phobert",
                    "display_name": "B1 — PhoBERT-base-v2 (Smart Truncation 256)",
                    "stage": "B1",
                    "status": "pending_training",
                    "device": "cuda_colab_t4",
                    "latency_ms": None,
                    "model_size_mb": None,
                    "p0_val": None,
                    "p1_dev": None,
                    "p1_test": None,
                    "notes": "Chạy trên Google Colab T4 bằng notebooks/train_b1_b2_colab.ipynb; đặt checkpoint vào outputs/models/b1_phobert/.",
                },
                {
                    "model_id": "b1_xlmr",
                    "display_name": "B1 — XLM-RoBERTa-base (Smart Truncation 512)",
                    "stage": "B1",
                    "status": "pending_training",
                    "device": "cuda_colab_t4",
                    "latency_ms": None,
                    "model_size_mb": None,
                    "p0_val": None,
                    "p1_dev": None,
                    "p1_test": None,
                    "notes": "Chạy trên Google Colab T4 bằng notebooks/train_b1_b2_colab.ipynb; đặt checkpoint vào outputs/models/b1_xlmr/.",
                },
                {
                    "model_id": "b2_evidence",
                    "display_name": "B2 — Evidence-Aware Fusion (B1 + Sim/Stat + NLI + Symbolic + Temp Scaling)",
                    "stage": "B2",
                    "status": "pending_training",
                    "device": "cuda_colab_t4",
                    "latency_ms": None,
                    "model_size_mb": None,
                    "p0_val": None,
                    "p1_dev": None,
                    "p1_test": None,
                    "notes": "Chạy sau khi có OOF probabilities của B1 trên Colab; lưu checkpoint vào outputs/models/b2_evidence/.",
                },
            ],
        }

    data["updated_at"] = datetime.now(timezone.utc).isoformat()
    models: list[dict[str, Any]] = data.setdefault("models", [])
    replaced = False
    for idx, item in enumerate(models):
        if item.get("model_id") == entry["model_id"]:
            merged = {**item, **entry}
            models[idx] = merged
            replaced = True
            break
    if not replaced:
        models.append(entry)

    comparison_path.parent.mkdir(parents=True, exist_ok=True)
    comparison_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate B0 TF-IDF + Calibrated LinearSVC.")
    parser.add_argument("--cfg", type=Path, default=Path("configs/b0_tfidf.json"))
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--train-csv", type=Path, default=Path("data/raw/vihallu-train.csv"))
    parser.add_argument("--test-csv", type=Path, default=Path("data/raw/vihallu-public-test.csv"))
    parser.add_argument("--gate0-dir", type=Path, default=Path("outputs/gate0"))
    parser.add_argument("--experiments-dir", type=Path, default=Path("experiments"))
    args = parser.parse_args()

    res = train_and_evaluate_b0(
        cfg_path=args.cfg,
        splits_dir=args.splits_dir,
        raw_train_csv=args.train_csv,
        raw_test_csv=args.test_csv,
        gate0_dir=args.gate0_dir,
        experiments_dir=args.experiments_dir,
    )
    print(
        f"[B0] P0 Val Macro-F1={res['p0_val']['macro_f1']:.4f} | "
        f"P1 Dev Macro-F1={res['p1_dev']['macro_f1']:.4f} | "
        f"P1 Test Macro-F1={res['p1_test']['macro_f1']:.4f} | "
        f"Latency={res['latency_ms']} ms | Size={res['model_size_mb']} MB"
    )


if __name__ == "__main__":
    main()
