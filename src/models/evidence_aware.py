"""B2 Evidence-Aware Fusion Model: B1 Probs + Similarity/Stat + NLI + Symbolic + Temperature Scaling.

Supports:
- Cumulative Ablation Study: `B1` -> `B1+sim_stat` -> `B1+sim_stat+NLI` -> `Full_B2`
- LightGBM meta-classifier (with automatic MLPClassifier fallback if LightGBM is unavailable)
- Post-hoc Temperature Scaling fitted on P1 Dev logits/log-probs to minimize NLL & ECE
- Saves complete bundle (`model.joblib`, `temperature.json`, `ablation_report.json`, `metrics.json`)
  under `outputs/models/b2_evidence/` for seamless pickup by `ModelRegistry`.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data.dataset import load_split_dataframes
from src.data.preprocess import ID2LABEL, LABEL2ID, LABELS
from src.evaluation.metrics import compute_classification_metrics
from src.features.entities import EntityFeatureExtractor
from src.features.nli import NLISignalExtractor
from src.features.similarity import SimilarityFeatureExtractor
from src.models.tfidf_svm import update_model_comparison


def apply_temperature_scaling(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Apply temperature scaling `softmax(log(p) / T)` to calibrated probability matrix."""
    eps = 1e-7
    clipped = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)
    log_p = np.log(clipped) / max(1e-3, float(temperature))
    log_p = log_p - log_p.max(axis=1, keepdims=True)
    exp_p = np.exp(log_p)
    return exp_p / exp_p.sum(axis=1, keepdims=True)


def fit_temperature(probs: np.ndarray, y_true: list[str], *, min_t: float = 0.2, max_t: float = 5.0) -> float:
    """Optimize scalar temperature T > 0 on Dev P1 minimizing negative log-likelihood."""
    y_idx = np.array([LABEL2ID[str(y).strip().lower()] for y in y_true], dtype=int)

    def nll(t: float) -> float:
        scaled = apply_temperature_scaling(probs, t)
        p_true = np.clip(scaled[np.arange(len(y_idx)), y_idx], 1e-9, 1.0)
        return float(-np.mean(np.log(p_true)))

    res = minimize_scalar(nll, bounds=(min_t, max_t), method="bounded")
    return round(float(res.x), 4)


def _build_meta_classifier(kind: str = "lightgbm", seed: int = 42) -> Any:
    if kind.lower() == "lightgbm":
        try:
            from lightgbm import LGBMClassifier

            return LGBMClassifier(
                n_estimators=250,
                learning_rate=0.05,
                num_leaves=31,
                subsample=0.85,
                colsample_bytree=0.85,
                class_weight="balanced",
                random_state=seed,
                verbose=-1,
            )
        except ImportError:
            pass
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=(64, 32),
                    max_iter=300,
                    early_stopping=True,
                    random_state=seed,
                ),
            ),
        ]
    )


def _extract_feature_blocks(
    df: pd.DataFrame,
    *,
    sim_extractor: SimilarityFeatureExtractor,
    nli_extractor: NLISignalExtractor,
    ent_extractor: EntityFeatureExtractor,
) -> dict[str, pd.DataFrame]:
    contexts = df["context"].fillna("").astype(str).tolist()
    prompts = df["prompt"].fillna("").astype(str).tolist()
    responses = df["response"].fillna("").astype(str).tolist()

    sim_df = pd.DataFrame(sim_extractor.extract_batch(contexts, prompts, responses))
    nli_df = pd.DataFrame(nli_extractor.extract_batch(contexts, prompts, responses))
    ent_df = pd.DataFrame(ent_extractor.extract_batch(contexts, responses))
    return {"sim_stat": sim_df, "nli": nli_df, "entity": ent_df}


def _assemble_stage_matrix(
    b1_probs: np.ndarray,
    blocks: dict[str, pd.DataFrame],
    stage: str,
) -> tuple[np.ndarray, list[str]]:
    base_cols = ["b1_prob_no", "b1_prob_intrinsic", "b1_prob_extrinsic"]
    parts = [pd.DataFrame(b1_probs, columns=base_cols)]
    if stage in ("B1+sim_stat", "B1+sim_stat+NLI", "Full_B2"):
        parts.append(blocks["sim_stat"].reset_index(drop=True))
    if stage in ("B1+sim_stat+NLI", "Full_B2"):
        parts.append(blocks["nli"].reset_index(drop=True))
    if stage == "Full_B2":
        parts.append(blocks["entity"].reset_index(drop=True))
    merged = pd.concat(parts, axis=1)
    return merged.to_numpy(dtype=np.float32), list(merged.columns)


def train_b2_evidence(
    cfg_path: Path = Path("configs/b2_evidence.json"),
    *,
    splits_dir: Path = Path("data/splits"),
    experiments_dir: Path = Path("experiments"),
    use_gpu_extractors: bool = False,
) -> dict[str, Any]:
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    seed = int(cfg.get("seed", 42))
    out_dir = Path(cfg.get("output_dir", "outputs/models/b2_evidence"))
    out_dir.mkdir(parents=True, exist_ok=True)

    b1_dir = Path(cfg["base_b1_dir"])
    for fname in ("train_probs.npy", "dev_probs.npy", "test_probs.npy"):
        if not (b1_dir / fname).exists():
            raise FileNotFoundError(
                f"Missing B1 OOF artifact {b1_dir / fname}. Run B1 training on Colab GPU first."
            )

    p1 = load_split_dataframes("P1", splits_dir)
    train_df, dev_df, test_df = p1["train"], p1["dev"], p1["test"]

    b1_train_probs = np.load(b1_dir / "train_probs.npy")
    b1_dev_probs = np.load(b1_dir / "dev_probs.npy")
    b1_test_probs = np.load(b1_dir / "test_probs.npy")

    device = "cuda" if use_gpu_extractors else "cpu"
    sim_ext = SimilarityFeatureExtractor(
        dense_model_name=cfg.get("dense_sim_model") if use_gpu_extractors else None,
        device=device,
    )
    nli_ext = NLISignalExtractor(
        model_name=cfg.get("nli_model") if use_gpu_extractors else None,
        device=device,
    )
    ent_ext = EntityFeatureExtractor()

    tr_blocks = _extract_feature_blocks(train_df, sim_extractor=sim_ext, nli_extractor=nli_ext, ent_extractor=ent_ext)
    dv_blocks = _extract_feature_blocks(dev_df, sim_extractor=sim_ext, nli_extractor=nli_ext, ent_extractor=ent_ext)
    te_blocks = _extract_feature_blocks(test_df, sim_extractor=sim_ext, nli_extractor=nli_ext, ent_extractor=ent_ext)

    y_tr = np.array([LABEL2ID[lbl] for lbl in train_df["label"]], dtype=int)
    y_dv_str = dev_df["label"].tolist()
    y_te_str = test_df["label"].tolist()

    ablation_stages: list[str] = cfg.get("ablation_stages", ["B1", "B1+sim_stat", "B1+sim_stat+NLI", "Full_B2"])
    ablation_results: list[dict[str, Any]] = []

    best_full_clf: Any = None
    best_full_cols: list[str] = []
    full_dev_probs = b1_dev_probs
    full_test_probs = b1_test_probs

    for stage in ablation_stages:
        if stage == "B1":
            dv_p = b1_dev_probs
            te_p = b1_test_probs
            cols = ["b1_prob_no", "b1_prob_intrinsic", "b1_prob_extrinsic"]
        else:
            X_tr, cols = _assemble_stage_matrix(b1_train_probs, tr_blocks, stage)
            X_dv, _ = _assemble_stage_matrix(b1_dev_probs, dv_blocks, stage)
            X_te, _ = _assemble_stage_matrix(b1_test_probs, te_blocks, stage)
            clf = _build_meta_classifier(str(cfg.get("meta_learner", "lightgbm")), seed=seed)
            clf.fit(X_tr, y_tr)
            dv_p = clf.predict_proba(X_dv)
            te_p = clf.predict_proba(X_te)
            if stage == "Full_B2":
                best_full_clf = clf
                best_full_cols = cols
                full_dev_probs = dv_p
                full_test_probs = te_p

        dv_metrics = compute_classification_metrics(y_dv_str, [LABELS[i] for i in dv_p.argmax(axis=1)], probs=dv_p)
        te_metrics = compute_classification_metrics(y_te_str, [LABELS[i] for i in te_p.argmax(axis=1)], probs=te_p)
        ablation_results.append(
            {
                "stage": stage,
                "num_features": len(cols),
                "p1_dev": dv_metrics,
                "p1_test": te_metrics,
            }
        )

    # Temperature Scaling fitted strictly on P1 Dev
    temp_cfg = cfg.get("temperature_scaling", {})
    optimal_temp = fit_temperature(
        full_dev_probs,
        y_dv_str,
        min_t=float(temp_cfg.get("min_t", 0.2)),
        max_t=float(temp_cfg.get("max_t", 5.0)),
    )
    cal_dev_probs = apply_temperature_scaling(full_dev_probs, optimal_temp)
    cal_test_probs = apply_temperature_scaling(full_test_probs, optimal_temp)

    cal_dev_metrics = compute_classification_metrics(
        y_dv_str, [LABELS[i] for i in cal_dev_probs.argmax(axis=1)], probs=cal_dev_probs
    )
    cal_test_metrics = compute_classification_metrics(
        y_te_str, [LABELS[i] for i in cal_test_probs.argmax(axis=1)], probs=cal_test_probs
    )

    # Measure meta-model CPU latency on test feature matrix
    X_te_full, _ = _assemble_stage_matrix(b1_test_probs, te_blocks, "Full_B2")
    t0 = time.perf_counter()
    if best_full_clf is not None:
        _ = best_full_clf.predict_proba(X_te_full)
    meta_latency_ms = round(((time.perf_counter() - t0) * 1000.0) / max(1, len(X_te_full)), 3)

    bundle = {
        "meta_classifier": best_full_clf,
        "feature_columns": best_full_cols,
        "temperature": optimal_temp,
        "base_b1_dir": str(b1_dir).replace("\\", "/"),
        "labels": list(LABELS),
    }
    model_path = out_dir / "model.joblib"
    joblib.dump(bundle, model_path, compress=3)
    size_mb = round(model_path.stat().st_size / (1024 * 1024), 3)

    (out_dir / "temperature.json").write_text(
        json.dumps(
            {
                "temperature": optimal_temp,
                "dev_ece_before": ablation_results[-1]["p1_dev"]["ece"],
                "dev_ece_after": cal_dev_metrics["ece"],
                "test_ece_before": ablation_results[-1]["p1_test"]["ece"],
                "test_ece_after": cal_test_metrics["ece"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (out_dir / "ablation_report.json").write_text(
        json.dumps({"stages": ablation_results, "calibrated_p1_test": cal_test_metrics}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_dir / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "label_map.json").write_text(
        json.dumps({"labels": list(LABELS), "label2id": LABEL2ID, "id2label": ID2LABEL}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    summary = {
        "model_id": cfg["model_id"],
        "display_name": cfg["display_name"],
        "stage": "B2",
        "status": "ready",
        "checkpoint_path": str(model_path).replace("\\", "/"),
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "device": device,
        "latency_ms": meta_latency_ms,
        "model_size_mb": size_mb,
        "temperature": optimal_temp,
        "p0_val": None,
        "p1_dev": cal_dev_metrics,
        "p1_test": cal_test_metrics,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    update_model_comparison(experiments_dir / "model_comparison.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train B2 Evidence-Aware fusion + Ablation + Temperature Scaling.")
    parser.add_argument("--cfg", type=Path, default=Path("configs/b2_evidence.json"))
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--experiments-dir", type=Path, default=Path("experiments"))
    parser.add_argument("--gpu-extractors", action="store_true")
    args = parser.parse_args()

    res = train_b2_evidence(
        args.cfg,
        splits_dir=args.splits_dir,
        experiments_dir=args.experiments_dir,
        use_gpu_extractors=args.gpu_extractors,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
