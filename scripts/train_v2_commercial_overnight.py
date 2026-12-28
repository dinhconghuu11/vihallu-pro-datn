"""Overnight Commercial V2 Training & Evaluation Pipeline for ViHallu (RTX 3050 4GB VRAM).

Strictly saves all artifacts inside `outputs/models_v2/`.
NEVER touches `outputs/models/`, `experiments/freeze_manifest.json`, `data/splits/p1_dev.csv`,
`data/splits/p1_test.csv`, or `data/app.db`.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import inspect
import json
import logging
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.pipeline import (  # noqa: E402
    build_focused_context,
    compat_prepare_for_model,
    extract_claim_evidence_alignment,
    extract_symbolic_signals,
    _split_sentences,
    _tokenize_words,
    _VN_STOPWORDS,
)

# ---------------------------------------------------------------------------
# Constants & Paths
# ---------------------------------------------------------------------------
OUT_DIR = ROOT / "outputs" / "models_v2"
LOG_PATH = OUT_DIR / "train_overnight.log"

P1_TRAIN_CSV = ROOT / "data" / "splits" / "p1_train.csv"
P1_DEV_CSV = ROOT / "data" / "splits" / "p1_dev.csv"
P1_TEST_CSV = ROOT / "data" / "splits" / "p1_test.csv"
STRESS_CSV = ROOT / "data" / "business_stress_test.csv"

LABELS = ("no", "intrinsic", "extrinsic")
LABEL2ID = {lbl: idx for idx, lbl in enumerate(LABELS)}
ID2LABEL = {idx: lbl for idx, lbl in enumerate(LABELS)}

BACKBONE_A_NAME = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
BACKBONE_B_CANDIDATES = [
    ("phobert", "vinai/phobert-base-v2", 256),
    ("xlmr_nli", "symanto/xlm-roberta-base-snli-mnli-anli-xnli", 512),
    ("xlmr_base", "FacebookAI/xlm-roberta-base", 512),
]
EMBED_MODEL_NAME = "intfloat/multilingual-e5-small"
SEED = 42


# ---------------------------------------------------------------------------
# Logging & Reproducibility
# ---------------------------------------------------------------------------
def setup_logger() -> logging.Logger:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("vihallu_v2")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S")

    fh = logging.FileHandler(LOG_PATH, mode="a", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    return logger


def flush_log(logger: logging.Logger) -> None:
    for h in logger.handlers:
        try:
            h.flush()
        except Exception:
            pass


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def free_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            torch.cuda.ipc_collect()


def canonical_text(text: str) -> str:
    s = unicodedata.normalize("NFKC", str(text or ""))
    s = s.lower()
    s = re.sub(r"\s+", " ", s).strip()
    return s


def canonical_hash(text: str) -> str:
    return hashlib.sha256(canonical_text(text).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Metrics & Calibration Helpers
# ---------------------------------------------------------------------------
def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_true).astype(np.float64)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        mask = (confidences > lo) & (confidences <= hi) if i > 0 else (confidences >= lo) & (confidences <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(accuracies[mask])) - float(np.mean(confidences[mask])))
    return round(float(ece), 4)


def compute_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    y_pred = np.argmax(probs, axis=1)
    f1s = f1_score(y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0)
    macro_f1 = float(np.mean(f1s))
    acc = float(accuracy_score(y_true, y_pred))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist()
    ece = compute_ece(probs, y_true)
    return {
        "n": int(len(y_true)),
        "macro_f1": round(macro_f1, 4),
        "accuracy": round(acc, 4),
        "per_class_f1": {
            "no": round(float(f1s[0]), 4),
            "intrinsic": round(float(f1s[1]), 4),
            "extrinsic": round(float(f1s[2]), 4),
        },
        "ece": ece,
        "confusion_matrix": cm,
    }


def fit_temperature_scaling(logits: np.ndarray, y_true: np.ndarray) -> float:
    def nll(t_arr: np.ndarray) -> float:
        t = float(np.clip(t_arr[0], 0.25, 10.0))
        scaled = logits / t
        probs = softmax(scaled, axis=1)
        p_true = np.clip(probs[np.arange(len(y_true)), y_true], 1e-12, 1.0)
        return float(-np.mean(np.log(p_true)))

    res = minimize(nll, x0=np.array([1.0]), method="Nelder-Mead", options={"maxiter": 200})
    return round(float(np.clip(res.x[0], 0.25, 10.0)), 4)


def apply_temp_and_mult(
    logits: np.ndarray,
    temperature: float = 1.0,
    multipliers: list[float] | None = None,
) -> np.ndarray:
    probs = softmax(logits / max(0.05, float(temperature)), axis=1)
    if multipliers is not None:
        m = np.asarray(multipliers, dtype=np.float64).reshape(1, 3)
        probs = probs * m
        probs = probs / np.clip(probs.sum(axis=1, keepdims=True), 1e-12, None)
    return probs


def compute_selective_curve(y_true: np.ndarray, probs: np.ndarray) -> list[dict[str, Any]]:
    conf = np.max(probs, axis=1)
    pred = np.argmax(probs, axis=1)
    rows: list[dict[str, Any]] = []
    for thr in [0.65, 0.70, 0.75, 0.80, 0.85, 0.90]:
        mask = conf >= thr
        cov = float(np.mean(mask))
        sel_acc = float(np.mean(pred[mask] == y_true[mask])) if np.any(mask) else 0.0
        rows.append(
            {
                "threshold": thr,
                "coverage": round(cov, 4),
                "auto_count": int(np.sum(mask)),
                "selective_accuracy": round(sel_acc, 4),
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Stage 0: Anti-Leakage Audit & Clean Commercial Hard-Negatives
# ---------------------------------------------------------------------------
_PERCENT_PAT = re.compile(r"\b(\d+(?:[.,]\d+)?)\s*%")
_YEAR_PAT = re.compile(r"\b((?:19|20)\d{2})\b")
_PLAIN_INT_PAT = re.compile(r"\b(\d{2,4})\b")

_NEGATION_SWAPS: list[tuple[str, str]] = [
    ("không được", "được phép"),
    ("không áp dụng", "được áp dụng"),
    ("không bao gồm", "bao gồm đầy đủ"),
    ("không hỗ trợ", "hỗ trợ đầy đủ"),
    ("không phải", "là"),
    ("chưa được", "đã được"),
    ("miễn phí", "thu phí dịch vụ"),
    ("tối đa", "tối thiểu"),
    ("tối thiểu", "tối đa"),
    ("nghiêm cấm", "cho phép"),
    ("chỉ áp dụng", "áp dụng rộng rãi cho mọi đối tượng"),
]

_EXTRINSIC_CLAUSES: list[str] = [
    " Ngoài ra, khách hàng còn được hưởng gói bảo hiểm mở rộng miễn phí trong 12 tháng đầu.",
    " Bên cạnh đó, chính sách này còn kèm theo ưu đãi hoàn tiền 5% khi thanh toán trực tuyến.",
    " Đồng thời, đơn vị triển khai cam kết hỗ trợ kỹ thuật trực tiếp 24/7 trên toàn quốc.",
    " Theo phụ lục bổ sung mới nhất, thời hạn áp dụng được gia hạn tự động thêm 02 năm.",
    " Ngoài các nội dung trên, chương trình còn tặng kèm phiếu mua hàng trị giá 500.000 đồng.",
    " Thông tin bổ sung cho thấy quy định này đã được phê duyệt đồng thời tại chi nhánh khu vực châu Á.",
    " Ngoài ra, người tham gia sẽ nhận được chứng nhận ưu tiên miễn phí kiểm định định kỳ hằng quý.",
    " Đồng thời, báo cáo nội bộ cũng ghi nhận mức thưởng hiệu suất bổ sung 10% vào cuối kỳ.",
]


def _make_intrinsic_variant(response: str, rng: random.Random) -> str | None:
    text = response.strip()
    if not text:
        return None

    # 1. Try negation / bound swap
    low = text.lower()
    for src, dst in _NEGATION_SWAPS:
        idx = low.find(src)
        if idx != -1:
            return text[:idx] + dst + text[idx + len(src) :]

    # 2. Try percentage perturbation
    m_pct = _PERCENT_PAT.search(text)
    if m_pct:
        raw_num = m_pct.group(1)
        sep = "," if "," in raw_num else "."
        try:
            val = float(raw_num.replace(",", "."))
            delta = rng.choice([-2.5, -1.5, 1.5, 2.5, 3.0])
            new_val = max(0.5, round(val + delta, 1))
            if abs(new_val - val) < 0.2:
                new_val = round(val + 2.0, 1)
            new_str = f"{new_val:.1f}".replace(".", sep) if ("," in raw_num or "." in raw_num) else str(int(round(new_val)))
            return text[: m_pct.start(1)] + new_str + text[m_pct.end(1) :]
        except ValueError:
            pass

    # 3. Try year perturbation
    m_yr = _YEAR_PAT.search(text)
    if m_yr:
        yr = int(m_yr.group(1))
        new_yr = yr + rng.choice([-3, -2, 2, 3])
        return text[: m_yr.start(1)] + str(new_yr) + text[m_yr.end(1) :]

    # 4. Try plain number perturbation
    m_num = _PLAIN_INT_PAT.search(text)
    if m_num:
        val = int(m_num.group(1))
        new_val = max(1, val + rng.choice([-15, -10, 10, 15, 25]))
        if new_val != val:
            return text[: m_num.start(1)] + str(new_val) + text[m_num.end(1) :]

    # 5. Fallback: clear polarity flip at sentence start if declarative
    if " là " in text and " không phải là " not in low:
        return text.replace(" là ", " không phải là ", 1)
    if " có " in text and " không có " not in low:
        return text.replace(" có ", " không có ", 1)
    return None


def prepare_stage0_data(logger: logging.Logger) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    clean_train_path = OUT_DIR / "train_v2_clean.csv"
    hardneg_path = OUT_DIR / "train_commercial_hardneg.csv"
    audit_path = OUT_DIR / "stage0_audit.json"

    df_dev = pd.read_csv(P1_DEV_CSV)
    df_test = pd.read_csv(P1_TEST_CSV)
    df_stress = pd.read_csv(STRESS_CSV)
    for df in (df_dev, df_test, df_stress):
        df["context"] = df["context"].fillna("").astype(str)
        df["prompt"] = df["prompt"].fillna("").astype(str)
        df["response"] = df["response"].fillna("").astype(str)
        df["label"] = df["label"].astype(str).str.strip().str.lower()

    if clean_train_path.exists() and audit_path.exists():
        logger.info("Stage 0: Resuming from existing clean dataset %s", clean_train_path)
        df_train_clean = pd.read_csv(clean_train_path)
        df_train_clean["context"] = df_train_clean["context"].fillna("").astype(str)
        df_train_clean["prompt"] = df_train_clean["prompt"].fillna("").astype(str)
        df_train_clean["response"] = df_train_clean["response"].fillna("").astype(str)
        df_train_clean["label"] = df_train_clean["label"].astype(str).str.strip().str.lower()
        df_train_clean["group_id"] = df_train_clean["group_id"].astype(str)
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        return df_train_clean, df_dev, df_test, df_stress, audit

    df_train_raw = pd.read_csv(P1_TRAIN_CSV)
    df_train_raw["context"] = df_train_raw["context"].fillna("").astype(str)
    df_train_raw["prompt"] = df_train_raw["prompt"].fillna("").astype(str)
    df_train_raw["response"] = df_train_raw["response"].fillna("").astype(str)
    df_train_raw["label"] = df_train_raw["label"].astype(str).str.strip().str.lower()
    df_train_raw["group_id"] = df_train_raw["context"].map(canonical_hash)

    # Build strict forbidden sets from dev + test + stress
    forbidden_ids: set[str] = set()
    forbidden_ctx_hashes: set[str] = set()
    forbidden_pairs: set[tuple[str, str]] = set()
    for eval_df in (df_dev, df_test, df_stress):
        if "id" in eval_df.columns:
            forbidden_ids.update(eval_df["id"].astype(str).tolist())
        for ctx, rsp in zip(eval_df["context"], eval_df["response"]):
            ch = canonical_hash(ctx)
            forbidden_ctx_hashes.add(ch)
            forbidden_pairs.add((ch, canonical_text(rsp)))

    # Filter p1_train strictly
    keep_mask = []
    removed_leak = 0
    for idx, row in df_train_raw.iterrows():
        rid = str(row.get("id", f"tr_{idx}"))
        ch = str(row["group_id"])
        pair = (ch, canonical_text(row["response"]))
        if rid in forbidden_ids or ch in forbidden_ctx_hashes or pair in forbidden_pairs:
            keep_mask.append(False)
            removed_leak += 1
        else:
            keep_mask.append(True)

    df_base = df_train_raw[keep_mask].copy().reset_index(drop=True)
    df_base["source"] = "p1_train"

    # Generate ~18% commercial hard-negatives ONLY from `no` rows in clean p1_train
    rng = random.Random(SEED)
    no_rows = df_base[df_base["label"] == "no"].sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    target_per_class = int(round(len(df_base) * 0.09))  # ~441 intrinsic + ~441 extrinsic (~18% total)

    hard_rows: list[dict[str, Any]] = []
    int_added = 0
    ext_added = 0
    seen_pairs: set[tuple[str, str]] = {
        (str(r["group_id"]), canonical_text(r["response"])) for _, r in df_base.iterrows()
    }

    for i, row in no_rows.iterrows():
        if int_added >= target_per_class and ext_added >= target_per_class:
            break
        gid = str(row["group_id"])
        ctx = str(row["context"])
        prm = str(row["prompt"])
        rsp = str(row["response"])

        if int_added < target_per_class:
            variant = _make_intrinsic_variant(rsp, rng)
            if variant and canonical_text(variant) != canonical_text(rsp):
                pair = (gid, canonical_text(variant))
                if pair not in seen_pairs and pair not in forbidden_pairs:
                    seen_pairs.add(pair)
                    hard_rows.append(
                        {
                            "id": f"hn_int_{row['id']}_{int_added}",
                            "context": ctx,
                            "prompt": prm,
                            "response": variant,
                            "label": "intrinsic",
                            "context_hash": gid,
                            "group_id": gid,
                            "source": "hardneg_intrinsic",
                        }
                    )
                    int_added += 1
                    continue

        if ext_added < target_per_class:
            clause = _EXTRINSIC_CLAUSES[ext_added % len(_EXTRINSIC_CLAUSES)]
            variant = rsp.rstrip() + clause
            pair = (gid, canonical_text(variant))
            if pair not in seen_pairs and pair not in forbidden_pairs:
                seen_pairs.add(pair)
                hard_rows.append(
                    {
                        "id": f"hn_ext_{row['id']}_{ext_added}",
                        "context": ctx,
                        "prompt": prm,
                        "response": variant,
                        "label": "extrinsic",
                        "context_hash": gid,
                        "group_id": gid,
                        "source": "hardneg_extrinsic",
                    }
                )
                ext_added += 1

    df_hardneg = pd.DataFrame(hard_rows)
    df_hardneg.to_csv(hardneg_path, index=False, encoding="utf-8-sig")

    cols = ["id", "context", "prompt", "response", "label", "context_hash", "group_id", "source"]
    df_train_clean = pd.concat([df_base[cols], df_hardneg[cols]], ignore_index=True)

    # Final hard verification: ZERO overlap with dev/test/stress
    train_hashes = set(df_train_clean["group_id"].astype(str))
    overlap_eval = len(train_hashes & forbidden_ctx_hashes)
    assert overlap_eval == 0, f"CRITICAL LEAKAGE DETECTED: {overlap_eval} overlapping contexts!"

    df_train_clean.to_csv(clean_train_path, index=False, encoding="utf-8-sig")
    audit = {
        "p1_train_raw_rows": int(len(df_train_raw)),
        "removed_leak_rows": int(removed_leak),
        "p1_train_clean_base_rows": int(len(df_base)),
        "hardneg_intrinsic_rows": int(int_added),
        "hardneg_extrinsic_rows": int(ext_added),
        "train_v2_total_rows": int(len(df_train_clean)),
        "augment_ratio_pct": round(100.0 * len(df_hardneg) / max(1, len(df_base)), 2),
        "label_distribution": df_train_clean["label"].value_counts().to_dict(),
        "unique_groups": int(df_train_clean["group_id"].nunique()),
        "overlap_with_dev_test_stress": int(overlap_eval),
    }
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Stage 0 Data Audit: %s", json.dumps(audit, ensure_ascii=False))
    flush_log(logger)
    return df_train_clean, df_dev, df_test, df_stress, audit


def resolve_backbone_b(logger: logging.Logger) -> tuple[str, str, int]:
    from transformers import AutoConfig

    for short_id, model_name, max_len in BACKBONE_B_CANDIDATES:
        try:
            _ = AutoConfig.from_pretrained(model_name)
            logger.info("Stage 0 Backbone B selected: %s (%s, max_len=%d)", short_id, model_name, max_len)
            return short_id, model_name, max_len
        except Exception as exc:
            logger.info("Stage 0 Backbone B skipped %s (%s: %s)", model_name, type(exc).__name__, str(exc)[:100])
    raise RuntimeError("No Backbone B candidate is accessible.")


def record_v1_baseline(logger: logging.Logger) -> dict[str, Any]:
    out_path = OUT_DIR / "v1_baseline_metrics.json"
    if out_path.exists():
        return json.loads(out_path.read_text(encoding="utf-8"))

    # Read frozen V1 benchmark (never modifying outputs/models/ or freeze_manifest.json)
    v1_info: dict[str, Any] = {}
    comp_path = ROOT / "experiments" / "model_comparison.json"
    if comp_path.exists():
        comp = json.loads(comp_path.read_text(encoding="utf-8"))
        for m in comp.get("models", []):
            if m.get("model_id") == "b2_evidence":
                v1_info["p1_test_frozen"] = m.get("p1_test")
                v1_info["p1_dev_frozen"] = m.get("p1_dev")
    bench_path = ROOT / "experiments" / "commercial_benchmark_v1a.json"
    if bench_path.exists():
        b = json.loads(bench_path.read_text(encoding="utf-8"))
        v1_info["p1_test_v1a_prod"] = b.get("p1_test")
        v1_info["business_stress_v1a_prod"] = b.get("business_stress_test")
    out_path.write_text(json.dumps(v1_info, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Stage 0 V1 baseline recorded to %s", out_path)
    return v1_info


# ---------------------------------------------------------------------------
# PyTorch Dataset & Smart Truncation
# ---------------------------------------------------------------------------
class HalluDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        tokenizer: Any,
        *,
        max_length: int = 512,
        min_context_tokens: int = 220,
        use_long_doc_focus: bool = False,
        use_pyvi: bool = False,
        has_labels: bool = True,
    ) -> None:
        self.items: list[dict[str, Any]] = []
        pyvi_tok = None
        if use_pyvi:
            from pyvi import ViTokenizer

            pyvi_tok = ViTokenizer.tokenize

        for _, row in df.iterrows():
            ctx = str(row["context"] or "").strip()
            prm = str(row["prompt"] or "").strip()
            rsp = str(row["response"] or "").strip()
            if use_long_doc_focus:
                ctx, _, _ = build_focused_context(ctx, rsp, prm, word_threshold=220, max_words=310)
            if pyvi_tok is not None:
                ctx = pyvi_tok(ctx)
                prm = pyvi_tok(prm) if prm else ""
                rsp = pyvi_tok(rsp)

            pr_text = f"PRM: {prm} \nRSP: {rsp}" if prm else f"RSP: {rsp}"
            ctx_text = f"CTX: {ctx}"

            pr_ids = list(tokenizer.encode(pr_text, add_special_tokens=False))
            ctx_ids = list(tokenizer.encode(ctx_text, add_special_tokens=False))

            num_special_fn = getattr(tokenizer, "num_special_tokens_to_add", None)
            num_special = int(num_special_fn(pair=True)) if callable(num_special_fn) else 4
            budget = max(16, max_length - num_special)
            max_pr = max(32, budget - min_context_tokens)
            if len(pr_ids) > max_pr:
                pr_ids = pr_ids[:max_pr]
            rem_ctx = max(0, budget - len(pr_ids))
            if len(ctx_ids) > rem_ctx:
                ctx_ids = ctx_ids[:rem_ctx]

            enc = compat_prepare_for_model(
                tokenizer,
                pr_ids,
                ctx_ids,
                truncation=False,
                max_length=max_length,
                return_attention_mask=True,
            )
            entry: dict[str, Any] = {
                "input_ids": enc["input_ids"],
                "attention_mask": enc["attention_mask"],
            }
            if has_labels:
                entry["labels"] = LABEL2ID[str(row["label"]).strip().lower()]
            self.items.append(entry)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.items[idx]


def make_collate_fn(pad_token_id: int):
    def collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_len = max(len(x["input_ids"]) for x in batch)
        input_ids = [x["input_ids"] + [pad_token_id] * (max_len - len(x["input_ids"])) for x in batch]
        attn = [x["attention_mask"] + [0] * (max_len - len(x["attention_mask"])) for x in batch]
        out: dict[str, torch.Tensor] = {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
        }
        if "labels" in batch[0]:
            out["labels"] = torch.tensor([x["labels"] for x in batch], dtype=torch.long)
        return out

    return collate


def predict_logits_batched(
    model: Any,
    dataset: HalluDataset,
    pad_token_id: int,
    *,
    batch_size: int = 8,
    use_bf16: bool = True,
    use_fp16: bool = False,
) -> np.ndarray:
    model.eval()
    device = next(model.parameters()).device
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=make_collate_fn(pad_token_id),
    )
    chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for batch in loader:
            ids = batch["input_ids"].to(device)
            attn = batch["attention_mask"].to(device)
            if device.type == "cuda" and (use_bf16 or use_fp16):
                dtype = torch.bfloat16 if use_bf16 else torch.float16
                with torch.amp.autocast("cuda", dtype=dtype):
                    logits = model(input_ids=ids, attention_mask=attn).logits
            else:
                logits = model(input_ids=ids, attention_mask=attn).logits
            chunks.append(logits.float().cpu().numpy())
    return np.vstack(chunks) if chunks else np.zeros((0, 3), dtype=np.float32)


# ---------------------------------------------------------------------------
# Stage 1: 2-Step Smoke Test + Auto Fold Count Decision
# ---------------------------------------------------------------------------
def freeze_giant_word_embeddings(model: Any, logger: logging.Logger) -> None:
    """Freeze multilingual vocab word_embeddings (~192M params) to cut >2GB VRAM & prevent overfit."""
    emb = model.get_input_embeddings()
    if emb is not None:
        emb.weight.requires_grad = False
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        logger.info(
            "Froze word_embeddings: trainable=%d / total=%d (%.1f%%)",
            trainable, total, 100.0 * trainable / max(1, total),
        )


def run_smoke_test(
    df_train: pd.DataFrame,
    logger: logging.Logger,
) -> dict[str, Any]:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments

    smoke_info_path = OUT_DIR / "smoke_test_result.json"
    if smoke_info_path.exists():
        info = json.loads(smoke_info_path.read_text(encoding="utf-8"))
        if info.get("passed"):
            logger.info("Stage 1 Smoke Test: Using existing PASS result: %s", json.dumps(info))
            return info

    logger.info("Stage 1: Running 2-step smoke test on Backbone A (%s)...", BACKBONE_A_NAME)
    flush_log(logger)
    set_seed(SEED)
    bf16_ok = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    ta_sig = inspect.signature(TrainingArguments.__init__)
    eval_param = "eval_strategy" if "eval_strategy" in ta_sig.parameters else "evaluation_strategy"

    tokenizer = AutoTokenizer.from_pretrained(BACKBONE_A_NAME)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    sub_df = df_train.iloc[:40].copy().reset_index(drop=True)
    ds = HalluDataset(sub_df, tokenizer, max_length=512, min_context_tokens=220)

    candidates_cfg = []
    if bf16_ok:
        candidates_cfg.append(("bf16_adafactor_bs2", True, "adafactor", 2, 8))
        candidates_cfg.append(("bf16_adafactor_bs1", True, "adafactor", 1, 16))
    candidates_cfg.append(("fp32_adafactor_bs2", False, "adafactor", 2, 8))
    candidates_cfg.append(("fp32_adafactor_bs1", False, "adafactor", 1, 16))

    smoke_dir = OUT_DIR / "_smoke_tmp"
    if smoke_dir.exists():
        shutil.rmtree(smoke_dir, ignore_errors=True)

    for cfg_label, try_bf16, optim_name, bs_train, grad_acc in candidates_cfg:
        free_gpu()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        try:
            model = AutoModelForSequenceClassification.from_pretrained(
                BACKBONE_A_NAME,
                num_labels=3,
                id2label=ID2LABEL,
                label2id=LABEL2ID,
                ignore_mismatched_sizes=True,
            )
            freeze_giant_word_embeddings(model, logger)
            model.gradient_checkpointing_enable()

            args_kwargs: dict[str, Any] = {
                "output_dir": str(smoke_dir),
                "max_steps": 3,
                "per_device_train_batch_size": bs_train,
                "gradient_accumulation_steps": grad_acc,
                "learning_rate": 1.5e-5,
                "lr_scheduler_type": "cosine",
                "warmup_steps": 1,
                "weight_decay": 0.01,
                "label_smoothing_factor": 0.05,
                "max_grad_norm": 1.0,
                "bf16": try_bf16,
                "fp16": False,  # NEVER fp16 for mDeBERTa-v3
                "gradient_checkpointing": True,
                "optim": optim_name,
                "logging_steps": 1,
                "save_strategy": "no",
                eval_param: "no",
                "report_to": "none",
                "dataloader_num_workers": 0,
                "seed": SEED,
            }
            ta = TrainingArguments(**args_kwargs)
            trainer = Trainer(
                model=model,
                args=ta,
                train_dataset=ds,
                data_collator=make_collate_fn(pad_id),
            )
            t0 = time.perf_counter()
            tr_out = trainer.train()
            elapsed = time.perf_counter() - t0
            loss_val = float(tr_out.training_loss)
            peak_gb = round(torch.cuda.max_memory_allocated() / 1e9, 3) if torch.cuda.is_available() else 0.0

            # Strict per-step check: every step must have finite loss > 0 AND finite grad_norm
            step_logs = [x for x in trainer.state.log_history if "loss" in x]
            bad_step = False
            for sl in step_logs:
                s_loss = float(sl.get("loss", float("nan")))
                s_gn = float(sl.get("grad_norm", 0.0))
                if not math.isfinite(s_loss) or s_loss <= 1e-6 or not math.isfinite(s_gn):
                    bad_step = True
                    logger.warning(
                        "Smoke [%s] unstable step detected: loss=%s grad_norm=%s",
                        cfg_label, sl.get("loss"), sl.get("grad_norm"),
                    )
                    break

            del trainer, model
            free_gpu()

            if bad_step or not math.isfinite(loss_val) or loss_val <= 1e-6:
                continue
            if peak_gb >= 3.6:
                logger.warning("Smoke [%s] peak VRAM %.3f GB >= 3.6 GB; trying lighter config.", cfg_label, peak_gb)
                continue

            # Exclude rough CUDA init overhead (~8s) for realistic steady-state sec/step
            steady_sec = max(1.0, (elapsed - min(elapsed * 0.4, 8.0)) / 3.0)
            steps_per_epoch_5 = math.ceil((len(df_train) * 0.8) / 16)
            steps_per_epoch_3 = math.ceil((len(df_train) * 0.67) / 16)
            est_5fold_hours = (steady_sec * steps_per_epoch_5 * 4 * 5) / 3600.0
            est_3fold_hours = (steady_sec * steps_per_epoch_3 * 4 * 3) / 3600.0
            n_folds_a = 5 if est_5fold_hours < 4.5 else 3

            result = {
                "passed": True,
                "config": cfg_label,
                "optim": optim_name,
                "bf16": try_bf16,
                "train_batch_size": bs_train,
                "grad_accum": grad_acc,
                "loss": round(loss_val, 5),
                "peak_vram_gb": peak_gb,
                "sec_per_step": round(steady_sec, 3),
                "est_5fold_hours": round(est_5fold_hours, 2),
                "est_3fold_hours": round(est_3fold_hours, 2),
                "chosen_folds_backbone_a": n_folds_a,
            }
            smoke_info_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
            if smoke_dir.exists():
                shutil.rmtree(smoke_dir, ignore_errors=True)
            logger.info("Stage 1 Smoke Test PASSED: %s", json.dumps(result, ensure_ascii=False))
            flush_log(logger)
            return result
        except Exception as exc:
            logger.warning("Smoke test attempt [%s] failed: %s: %s", cfg_label, type(exc).__name__, exc)
            free_gpu()
    raise RuntimeError("Stage 1 Smoke Test failed for all precision/optimizer configurations.")


# ---------------------------------------------------------------------------
# Stage 2: K-Fold OOF Training (Backbone A & Backbone B)
# ---------------------------------------------------------------------------
def train_kfold_backbone(
    *,
    tag: str,
    model_name: str,
    df_train: pd.DataFrame,
    df_dev: pd.DataFrame,
    df_test: pd.DataFrame,
    df_stress: pd.DataFrame,
    n_splits: int,
    max_length: int,
    learning_rate: float,
    num_epochs: int,
    use_bf16: bool,
    use_fp16: bool,
    optim_name: str,
    train_batch_size: int = 2,
    grad_accum: int = 8,
    use_pyvi: bool = False,
    logger: logging.Logger,
) -> dict[str, Any]:
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        EarlyStoppingCallback,
        Trainer,
        TrainingArguments,
    )

    bb_dir = OUT_DIR / tag
    bb_dir.mkdir(parents=True, exist_ok=True)
    summary_path = bb_dir / "oof_summary.json"
    if summary_path.exists() and (bb_dir / "oof_logits.npy").exists():
        logger.info("Stage 2 [%s]: Already completed; loading %s", tag, summary_path)
        return json.loads(summary_path.read_text(encoding="utf-8"))

    logger.info(
        "Stage 2 [%s]: Starting %d-Fold OOF (%s, max_len=%d, lr=%.1e, epochs=%d, bf16=%s, fp16=%s, optim=%s)",
        tag, n_splits, model_name, max_length, learning_rate, num_epochs, use_bf16, use_fp16, optim_name,
    )
    flush_log(logger)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    min_ctx = 128 if max_length <= 256 else 220

    ds_dev = HalluDataset(df_dev, tokenizer, max_length=max_length, min_context_tokens=min_ctx, use_pyvi=use_pyvi)
    ds_test = HalluDataset(df_test, tokenizer, max_length=max_length, min_context_tokens=min_ctx, use_pyvi=use_pyvi)
    ds_stress = HalluDataset(
        df_stress, tokenizer, max_length=max_length, min_context_tokens=min_ctx,
        use_long_doc_focus=True, use_pyvi=use_pyvi,
    )

    y_all = np.array([LABEL2ID[x] for x in df_train["label"]], dtype=np.int64)
    groups = df_train["group_id"].astype(str).to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)

    ta_sig = inspect.signature(TrainingArguments.__init__)
    eval_param = "eval_strategy" if "eval_strategy" in ta_sig.parameters else "evaluation_strategy"

    def compute_hf_metrics(eval_pred: Any) -> dict[str, float]:
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        mf1 = float(f1_score(labels, preds, average="macro", zero_division=0))
        acc = float(accuracy_score(labels, preds))
        return {"macro_f1": mf1, "accuracy": acc}

    oof_logits = np.zeros((len(df_train), 3), dtype=np.float32)
    dev_logits_folds: list[np.ndarray] = []
    test_logits_folds: list[np.ndarray] = []
    stress_logits_folds: list[np.ndarray] = []
    fold_records: list[dict[str, Any]] = []

    for fold_idx, (tr_idx, va_idx) in enumerate(sgkf.split(df_train, y_all, groups)):
        # Hard check: ZERO group overlap between train and val
        assert len(set(groups[tr_idx]) & set(groups[va_idx])) == 0, f"Group leakage in fold {fold_idx}!"

        fold_dir = bb_dir / f"fold_{fold_idx}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        fm_path = fold_dir / "fold_metrics.json"
        val_lp = fold_dir / "val_logits.npy"
        dev_lp = fold_dir / "dev_logits.npy"
        test_lp = fold_dir / "test_logits.npy"
        stress_lp = fold_dir / "stress_logits.npy"

        if fm_path.exists() and val_lp.exists() and dev_lp.exists() and test_lp.exists() and stress_lp.exists():
            fm = json.loads(fm_path.read_text(encoding="utf-8"))
            v_log = np.load(val_lp)
            if v_log.shape[0] == len(va_idx):
                logger.info(
                    "Stage 2 [%s] Fold %d/%d: Resumed from checkpoint (val Macro-F1=%.4f, dev Macro-F1=%.4f)",
                    tag, fold_idx + 1, n_splits, fm["val"]["macro_f1"], fm["dev"]["macro_f1"],
                )
                oof_logits[va_idx] = v_log
                dev_logits_folds.append(np.load(dev_lp))
                test_logits_folds.append(np.load(test_lp))
                stress_logits_folds.append(np.load(stress_lp))
                fold_records.append(fm)
                flush_log(logger)
                continue

        logger.info("Stage 2 [%s] Fold %d/%d: Training (train=%d, val=%d)...", tag, fold_idx + 1, n_splits, len(tr_idx), len(va_idx))
        flush_log(logger)
        set_seed(SEED + fold_idx)
        free_gpu()

        ds_tr = HalluDataset(df_train.iloc[tr_idx], tokenizer, max_length=max_length, min_context_tokens=min_ctx, use_pyvi=use_pyvi)
        ds_va = HalluDataset(df_train.iloc[va_idx], tokenizer, max_length=max_length, min_context_tokens=min_ctx, use_pyvi=use_pyvi)

        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=3,
            id2label=ID2LABEL,
            label2id=LABEL2ID,
            ignore_mismatched_sizes=True,
        )
        freeze_giant_word_embeddings(model, logger)
        model.gradient_checkpointing_enable()

        total_train_steps = max(1, math.ceil(len(ds_tr) / 16) * num_epochs)
        warmup_steps = max(1, int(round(total_train_steps * 0.1)))
        args_kwargs: dict[str, Any] = {
            "output_dir": str(fold_dir),
            "num_train_epochs": num_epochs,
            "per_device_train_batch_size": train_batch_size,
            "per_device_eval_batch_size": 8,
            "gradient_accumulation_steps": grad_accum,
            "learning_rate": learning_rate,
            "lr_scheduler_type": "cosine",
            "warmup_steps": warmup_steps,
            "weight_decay": 0.01,
            "label_smoothing_factor": 0.05,
            "max_grad_norm": 1.0,
            "bf16": use_bf16,
            "fp16": use_fp16,
            "gradient_checkpointing": True,
            "optim": optim_name,
            eval_param: "epoch",
            "save_strategy": "epoch",
            "save_total_limit": 1,
            "load_best_model_at_end": True,
            "metric_for_best_model": "macro_f1",
            "greater_is_better": True,
            "logging_steps": 50,
            "report_to": "none",
            "dataloader_num_workers": 0,
            "seed": SEED + fold_idx,
        }
        ta = TrainingArguments(**args_kwargs)
        trainer = Trainer(
            model=model,
            args=ta,
            train_dataset=ds_tr,
            eval_dataset=ds_va,
            data_collator=make_collate_fn(pad_id),
            compute_metrics=compute_hf_metrics,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
        )

        t0 = time.perf_counter()
        trainer.train()
        train_min = round((time.perf_counter() - t0) / 60.0, 2)

        # Save best model cleanly to fold_dir/best and remove raw checkpoint-* dirs
        best_dir = fold_dir / "best"
        trainer.save_model(str(best_dir))
        tokenizer.save_pretrained(str(best_dir))
        for ckpt in fold_dir.glob("checkpoint-*"):
            if ckpt.is_dir():
                shutil.rmtree(ckpt, ignore_errors=True)

        # Predict logits on val, dev, test, stress
        val_logits = predict_logits_batched(trainer.model, ds_va, pad_id, use_bf16=use_bf16, use_fp16=use_fp16)
        dev_logits = predict_logits_batched(trainer.model, ds_dev, pad_id, use_bf16=use_bf16, use_fp16=use_fp16)
        test_logits = predict_logits_batched(trainer.model, ds_test, pad_id, use_bf16=use_bf16, use_fp16=use_fp16)
        stress_logits = predict_logits_batched(trainer.model, ds_stress, pad_id, use_bf16=use_bf16, use_fp16=use_fp16)

        np.save(val_lp, val_logits)
        np.save(dev_lp, dev_logits)
        np.save(test_lp, test_logits)
        np.save(stress_lp, stress_logits)

        val_m = compute_metrics(y_all[va_idx], softmax(val_logits, axis=1))
        dev_y = np.array([LABEL2ID[x] for x in df_dev["label"]], dtype=np.int64)
        dev_m = compute_metrics(dev_y, softmax(dev_logits, axis=1))
        fm = {
            "fold": fold_idx,
            "train_minutes": train_min,
            "val": val_m,
            "dev": dev_m,
            "best_dir": str(best_dir),
        }
        fm_path.write_text(json.dumps(fm, ensure_ascii=False, indent=2), encoding="utf-8")

        oof_logits[va_idx] = val_logits
        dev_logits_folds.append(dev_logits)
        test_logits_folds.append(test_logits)
        stress_logits_folds.append(stress_logits)
        fold_records.append(fm)

        logger.info(
            "Stage 2 [%s] Fold %d/%d DONE (%.1f min) -> val Macro-F1=%.4f, dev Macro-F1=%.4f",
            tag, fold_idx + 1, n_splits, train_min, val_m["macro_f1"], dev_m["macro_f1"],
        )
        flush_log(logger)

        del trainer, model
        free_gpu()

    # Aggregate OOF & fold-mean logits
    dev_mean = np.mean(np.stack(dev_logits_folds, axis=0), axis=0)
    test_mean = np.mean(np.stack(test_logits_folds, axis=0), axis=0)
    stress_mean = np.mean(np.stack(stress_logits_folds, axis=0), axis=0)

    np.save(bb_dir / "oof_logits.npy", oof_logits)
    np.save(bb_dir / "dev_logits.npy", dev_mean)
    np.save(bb_dir / "test_logits.npy", test_mean)
    np.save(bb_dir / "stress_logits.npy", stress_mean)

    dev_y = np.array([LABEL2ID[x] for x in df_dev["label"]], dtype=np.int64)
    best_fold = max(fold_records, key=lambda x: x["dev"]["macro_f1"])
    summary = {
        "tag": tag,
        "model_name": model_name,
        "n_splits": n_splits,
        "max_length": max_length,
        "oof_metrics": compute_metrics(y_all, softmax(oof_logits, axis=1)),
        "dev_ensemble_metrics": compute_metrics(dev_y, softmax(dev_mean, axis=1)),
        "best_fold_idx": best_fold["fold"],
        "best_fold_dir": best_fold["best_dir"],
        "folds": fold_records,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info(
        "Stage 2 [%s] SUMMARY -> OOF Macro-F1=%.4f, Dev Ensemble Macro-F1=%.4f, Best Fold=%d",
        tag, summary["oof_metrics"]["macro_f1"], summary["dev_ensemble_metrics"]["macro_f1"], best_fold["fold"],
    )
    flush_log(logger)
    return summary


# ---------------------------------------------------------------------------
# Stage 3: Commercial Evidence Features (Cached Parquet per Split)
# ---------------------------------------------------------------------------
def _logits_to_meta_feats(logits_a: np.ndarray, logits_b: np.ndarray) -> pd.DataFrame:
    pa = softmax(logits_a, axis=1)
    pb = softmax(logits_b, axis=1)

    def _stats(p: np.ndarray, prefix: str) -> dict[str, np.ndarray]:
        p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
        log_odds = np.log(p_clip / (1.0 - p_clip))
        entropy = -np.sum(p_clip * np.log(p_clip), axis=1)
        part = np.sort(p, axis=1)
        margin = part[:, -1] - part[:, -2]
        return {
            f"{prefix}_p_no": p[:, 0],
            f"{prefix}_p_int": p[:, 1],
            f"{prefix}_p_ext": p[:, 2],
            f"{prefix}_lo_no": log_odds[:, 0],
            f"{prefix}_lo_int": log_odds[:, 1],
            f"{prefix}_lo_ext": log_odds[:, 2],
            f"{prefix}_entropy": entropy,
            f"{prefix}_margin": margin,
        }

    cols: dict[str, np.ndarray] = {}
    cols.update(_stats(pa, "ba"))
    cols.update(_stats(pb, "bb"))

    # Disagreement: JS divergence & L1 diff
    m = 0.5 * (pa + pb)
    kl_am = np.sum(np.clip(pa, 1e-7, 1.0) * np.log(np.clip(pa, 1e-7, 1.0) / np.clip(m, 1e-7, 1.0)), axis=1)
    kl_bm = np.sum(np.clip(pb, 1e-7, 1.0) * np.log(np.clip(pb, 1e-7, 1.0) / np.clip(m, 1e-7, 1.0)), axis=1)
    cols["js_div_ab"] = 0.5 * (kl_am + kl_bm)
    cols["l1_diff_ab"] = np.sum(np.abs(pa - pb), axis=1)
    return pd.DataFrame(cols)


def _lcs_length(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    # Bound lengths for speed
    a = a[:120]
    b = b[:240]
    prev = [0] * (len(b) + 1)
    for tok_a in a:
        curr = [0] * (len(b) + 1)
        for j, tok_b in enumerate(b, start=1):
            if tok_a == tok_b:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = prev[j] if prev[j] >= curr[j - 1] else curr[j - 1]
        prev = curr
    return prev[-1]


def extract_evidence_features_for_split(
    split_name: str,
    df: pd.DataFrame,
    logits_a: np.ndarray,
    logits_b: np.ndarray,
    logger: logging.Logger,
) -> pd.DataFrame:
    cache_path = OUT_DIR / f"features_{split_name}.parquet"
    if cache_path.exists():
        feat_df = pd.read_parquet(cache_path)
        if len(feat_df) == len(df):
            logger.info("Stage 3 [%s]: Loaded cached features (%d rows, %d cols)", split_name, len(feat_df), feat_df.shape[1])
            return feat_df

    logger.info("Stage 3 [%s]: Extracting commercial evidence features for %d rows...", split_name, len(df))
    flush_log(logger)
    t0 = time.perf_counter()

    base_df = _logits_to_meta_feats(logits_a, logits_b)

    # 1. Claim-evidence alignment + symbolic features (CPU)
    all_pairs: list[tuple[str, str]] = []
    pair_owners: list[int] = []
    sym_rows: list[dict[str, float]] = []

    for idx, row in df.iterrows():
        ctx = str(row["context"] or "").strip()
        rsp = str(row["response"] or "").strip()
        claims = extract_claim_evidence_alignment(ctx, rsp, max_claims=10)
        sym = extract_symbolic_signals(ctx, rsp)

        for c in claims:
            ev = str(c.get("evidence") or "").strip() or ctx[:400]
            cl = str(c.get("claim") or "").strip()
            if ev and cl:
                all_pairs.append((ev, cl))
                pair_owners.append(int(idx))

        mismatch_cnt = sum(len(c.get("mismatch_numbers") or []) for c in claims)
        ctx_toks = _tokenize_words(ctx)
        rsp_toks = _tokenize_words(rsp)
        ctx_content = {t for t in ctx_toks if t not in _VN_STOPWORDS}
        rsp_content = [t for t in rsp_toks if t not in _VN_STOPWORDS]
        novel_content_ratio = (
            sum(1 for t in rsp_content if t not in ctx_content) / max(1, len(rsp_content))
        )
        unmatched_ent_cnt = len(sym.get("unmatched_entities") or [])
        novel_ent_ratio = unmatched_ent_cnt / max(1, len(rsp_content))
        num_overlap = float(sym.get("number_overlap_ratio", 1.0))
        num_novel_ratio = max(0.0, 1.0 - num_overlap)
        len_ratio = len(rsp_toks) / max(1, len(ctx_toks))
        rouge_l_prec = _lcs_length(rsp_toks, ctx_toks) / max(1, len(rsp_toks))

        sym_rows.append(
            {
                "num_mismatch_count": float(mismatch_cnt),
                "num_novel_ratio": round(num_novel_ratio, 4),
                "percent_mismatch": float(bool(sym.get("numeric_mismatch")) and ("%" in rsp or "phần trăm" in rsp.lower())),
                "year_date_mismatch": float(bool(sym.get("date_mismatch"))),
                "negation_polarity_flip": float(bool(sym.get("negation_flip"))),
                "novel_entity_ratio": round(novel_ent_ratio, 4),
                "novel_content_token_ratio": round(novel_content_ratio, 4),
                "length_ratio": round(len_ratio, 4),
                "rouge_l_precision": round(rouge_l_prec, 4),
            }
        )

    # 2. Batch sentence-level NLI on GPU (FP16 inference, cached mDeBERTa)
    nli_max_con = np.zeros(len(df), dtype=np.float32)
    nli_mean_con = np.zeros(len(df), dtype=np.float32)
    nli_min_ent = np.full(len(df), 0.5, dtype=np.float32)

    if all_pairs:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        free_gpu()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        nli_tok = AutoTokenizer.from_pretrained(BACKBONE_A_NAME, local_files_only=True)
        nli_mod = AutoModelForSequenceClassification.from_pretrained(BACKBONE_A_NAME, local_files_only=True).eval()
        if device == "cuda":
            nli_mod = nli_mod.to(dtype=torch.float16, device="cuda")

        id2l = getattr(nli_mod.config, "id2label", {}) or {}
        ent_idx, con_idx = 0, 2
        for k, v in id2l.items():
            lv = str(v).lower()
            if "entail" in lv:
                ent_idx = int(k)
            elif "contra" in lv:
                con_idx = int(k)

        per_row_con: dict[int, list[float]] = {}
        per_row_ent: dict[int, list[float]] = {}
        bs = 16 if device == "cuda" else 8
        with torch.inference_mode():
            for st in range(0, len(all_pairs), bs):
                chunk = all_pairs[st : st + bs]
                enc = nli_tok(
                    [p for p, _ in chunk],
                    [h for _, h in chunk],
                    padding=True,
                    truncation=True,
                    max_length=256,
                    return_tensors="pt",
                )
                if device == "cuda":
                    enc = {k: v.to("cuda") for k, v in enc.items()}
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        lg = nli_mod(**enc).logits
                else:
                    lg = nli_mod(**enc).logits
                pr = torch.softmax(lg.float(), dim=-1).cpu().numpy()
                for j, row_p in enumerate(pr):
                    owner = pair_owners[st + j]
                    per_row_con.setdefault(owner, []).append(float(row_p[con_idx]))
                    per_row_ent.setdefault(owner, []).append(float(row_p[ent_idx]))

        for owner, cons in per_row_con.items():
            nli_max_con[owner] = max(cons)
            nli_mean_con[owner] = float(np.mean(cons))
            nli_min_ent[owner] = min(per_row_ent[owner])

        del nli_mod, nli_tok
        free_gpu()

    # 3. Batch sentence-level cosine similarity (cached multilingual-e5-small)
    min_cos = np.full(len(df), 0.5, dtype=np.float32)
    mean_cos = np.full(len(df), 0.5, dtype=np.float32)
    if all_pairs:
        try:
            from sentence_transformers import SentenceTransformer

            free_gpu()
            device = "cuda" if torch.cuda.is_available() else "cpu"
            embedder = SentenceTransformer(EMBED_MODEL_NAME, device=device, local_files_only=True)
            premises = [f"passage: {p}" for p, _ in all_pairs]
            hyps = [f"query: {h}" for _, h in all_pairs]
            emb_p = embedder.encode(premises, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
            emb_h = embedder.encode(hyps, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
            sims = np.sum(emb_p * emb_h, axis=1)

            per_row_sim: dict[int, list[float]] = {}
            for j, s_val in enumerate(sims):
                per_row_sim.setdefault(pair_owners[j], []).append(float(s_val))
            for owner, s_list in per_row_sim.items():
                min_cos[owner] = min(s_list)
                mean_cos[owner] = float(np.mean(s_list))

            del embedder
            free_gpu()
        except Exception as exc:
            logger.warning("Stage 3 [%s]: E5 embedder unavailable (%s); using lexical fallback.", split_name, exc)

    extra_df = pd.DataFrame(sym_rows)
    extra_df["claim_max_contradiction"] = nli_max_con
    extra_df["claim_mean_contradiction"] = nli_mean_con
    extra_df["claim_min_entailment"] = nli_min_ent
    extra_df["claim_min_cosine_sim"] = min_cos
    extra_df["claim_mean_cosine_sim"] = mean_cos

    full_df = pd.concat([base_df.reset_index(drop=True), extra_df.reset_index(drop=True)], axis=1)
    full_df.to_parquet(cache_path, index=False)
    logger.info(
        "Stage 3 [%s]: Extracted %d cols in %.1fs -> %s",
        split_name, full_df.shape[1], time.perf_counter() - t0, cache_path,
    )
    flush_log(logger)
    return full_df


# ---------------------------------------------------------------------------
# Stage 4: Meta-Stacking V2 (M1..M4), Temperature Scaling & Thresholds
# ---------------------------------------------------------------------------
def train_meta_stacking(
    X_oof: pd.DataFrame,
    y_oof: np.ndarray,
    groups_oof: np.ndarray,
    X_dev: pd.DataFrame,
    y_dev: np.ndarray,
    logits_a_dev: np.ndarray,
    logits_b_dev: np.ndarray,
    logits_a_oof: np.ndarray,
    logits_b_oof: np.ndarray,
    logger: logging.Logger,
) -> dict[str, Any]:
    import lightgbm as lgb

    feature_cols = list(X_oof.columns)
    X_tr_np = X_oof.to_numpy(dtype=np.float32)
    X_dv_np = X_dev.to_numpy(dtype=np.float32)

    candidates: dict[str, dict[str, Any]] = {}

    # M1: Weighted Logit Blending (SLSQP on p1_dev)
    def blend_nll(w_arr: np.ndarray) -> float:
        w = float(np.clip(w_arr[0], 0.0, 1.0))
        lg = w * logits_a_dev + (1.0 - w) * logits_b_dev
        pr = softmax(lg, axis=1)
        return float(-np.mean(np.log(np.clip(pr[np.arange(len(y_dev)), y_dev], 1e-12, 1.0))))

    res_w = minimize(blend_nll, x0=np.array([0.6]), bounds=[(0.0, 1.0)], method="SLSQP")
    best_w = round(float(res_w.x[0]), 4)
    m1_dev_logits = best_w * logits_a_dev + (1.0 - best_w) * logits_b_dev
    m1_dev_probs = softmax(m1_dev_logits, axis=1)
    candidates["M1_weighted_blend"] = {
        "dev_metrics": compute_metrics(y_dev, m1_dev_probs),
        "dev_logits": m1_dev_logits,
        "weight_a": best_w,
    }

    # M2: Regularized LogisticRegression (tune C on OOF GroupKFold CV)
    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_tr_np)
    X_dv_sc = scaler.transform(X_dv_np)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    best_c, best_cv_f1 = 0.2, -1.0
    for c_val in [0.02, 0.05, 0.1, 0.2, 0.5, 1.0]:
        cv_preds = np.zeros_like(y_oof)
        for tr_i, va_i in sgkf.split(X_tr_sc, y_oof, groups_oof):
            clf = LogisticRegression(C=c_val, max_iter=1000, random_state=SEED)
            clf.fit(X_tr_sc[tr_i], y_oof[tr_i])
            cv_preds[va_i] = clf.predict(X_tr_sc[va_i])
        f1_c = float(f1_score(y_oof, cv_preds, average="macro"))
        if f1_c > best_cv_f1:
            best_cv_f1 = f1_c
            best_c = c_val
    m2_clf = LogisticRegression(C=best_c, max_iter=1000, random_state=SEED)
    m2_clf.fit(X_tr_sc, y_oof)
    m2_dev_probs = m2_clf.predict_proba(X_dv_sc)
    m2_dev_logits = np.log(np.clip(m2_dev_probs, 1e-7, 1.0))
    candidates["M2_logreg"] = {
        "dev_metrics": compute_metrics(y_dev, m2_dev_probs),
        "dev_logits": m2_dev_logits,
        "best_C": best_c,
        "cv_macro_f1": round(best_cv_f1, 4),
    }

    # M3: Shallow regularized LightGBM
    best_lgb_model = None
    best_lgb_dev_f1 = -1.0
    best_lgb_cfg: dict[str, Any] = {}
    for max_depth, num_leaves in [(3, 7), (4, 15)]:
        for lr in [0.03, 0.05]:
            clf = lgb.LGBMClassifier(
                objective="multiclass",
                num_class=3,
                n_estimators=260,
                learning_rate=lr,
                max_depth=max_depth,
                num_leaves=num_leaves,
                min_child_samples=30,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=1.0,
                reg_lambda=5.0,
                random_state=SEED,
                n_jobs=4,
                verbose=-1,
            )
            clf.fit(X_tr_np, y_oof)
            pr = clf.predict_proba(X_dv_np)
            mf1 = float(f1_score(y_dev, np.argmax(pr, axis=1), average="macro"))
            if mf1 > best_lgb_dev_f1:
                best_lgb_dev_f1 = mf1
                best_lgb_model = clf
                best_lgb_cfg = {"max_depth": max_depth, "num_leaves": num_leaves, "learning_rate": lr}
    m3_dev_probs = best_lgb_model.predict_proba(X_dv_np)
    m3_dev_logits = np.log(np.clip(m3_dev_probs, 1e-7, 1.0))
    candidates["M3_lightgbm"] = {
        "dev_metrics": compute_metrics(y_dev, m3_dev_probs),
        "dev_logits": m3_dev_logits,
        "cfg": best_lgb_cfg,
    }

    # M4: Blend M1 + M3 (optimize blend alpha on p1_dev)
    best_alpha, best_m4_f1 = 0.5, -1.0
    for alpha in np.linspace(0.1, 0.9, 17):
        lg = alpha * m1_dev_logits + (1.0 - alpha) * m3_dev_logits
        mf1 = float(f1_score(y_dev, np.argmax(lg, axis=1), average="macro"))
        if mf1 > best_m4_f1:
            best_m4_f1 = mf1
            best_alpha = round(float(alpha), 3)
    m4_dev_logits = best_alpha * m1_dev_logits + (1.0 - best_alpha) * m3_dev_logits
    m4_dev_probs = softmax(m4_dev_logits, axis=1)
    candidates["M4_blend_M1_M3"] = {
        "dev_metrics": compute_metrics(y_dev, m4_dev_probs),
        "dev_logits": m4_dev_logits,
        "alpha_m1": best_alpha,
    }

    for name, info in candidates.items():
        logger.info("Stage 4 Meta [%s]: dev Macro-F1=%.4f, Acc=%.4f, ECE=%.4f", name, info["dev_metrics"]["macro_f1"], info["dev_metrics"]["accuracy"], info["dev_metrics"]["ece"])

    best_name = max(candidates.keys(), key=lambda k: candidates[k]["dev_metrics"]["macro_f1"])
    best_dev_logits = candidates[best_name]["dev_logits"]
    raw_dev_f1 = candidates[best_name]["dev_metrics"]["macro_f1"]

    # Temperature Scaling on p1_dev
    temp = fit_temperature_scaling(best_dev_logits, y_dev)
    cal_dev_probs = apply_temp_and_mult(best_dev_logits, temperature=temp)
    cal_dev_metrics = compute_metrics(y_dev, cal_dev_probs)

    # Optional 3-class multipliers (apply ONLY if gain >= +0.003 on p1_dev)
    def neg_f1(m_arr: np.ndarray) -> float:
        m = np.clip(m_arr, 0.7, 1.4)
        pr = apply_temp_and_mult(best_dev_logits, temperature=temp, multipliers=m.tolist())
        return -float(f1_score(y_dev, np.argmax(pr, axis=1), average="macro"))

    res_m = minimize(neg_f1, x0=np.array([1.0, 1.0, 1.0]), method="Nelder-Mead", options={"maxiter": 250})
    cand_mult = [round(float(x), 4) for x in np.clip(res_m.x, 0.7, 1.4)]
    cand_probs = apply_temp_and_mult(best_dev_logits, temperature=temp, multipliers=cand_mult)
    cand_f1 = float(f1_score(y_dev, np.argmax(cand_probs, axis=1), average="macro"))

    if cand_f1 - raw_dev_f1 >= 0.003:
        chosen_mult = cand_mult
        final_dev_probs = cand_probs
        mult_applied = True
    else:
        chosen_mult = [1.0, 1.0, 1.0]
        final_dev_probs = cal_dev_probs
        mult_applied = False

    sel_curve = compute_selective_curve(y_dev, final_dev_probs)
    rec_thr = 0.85
    for row in sel_curve:
        if row["selective_accuracy"] >= 0.95 and row["coverage"] >= 0.30:
            rec_thr = row["threshold"]
            break

    bundle = {
        "best_meta_name": best_name,
        "feature_columns": feature_cols,
        "weight_a": best_w,
        "alpha_m1": best_alpha,
        "scaler": scaler,
        "m2_logreg": m2_clf,
        "m3_lightgbm": best_lgb_model,
        "temperature": temp,
        "class_multipliers": chosen_mult,
        "multipliers_applied": mult_applied,
        "recommended_auto_threshold": rec_thr,
        "dev_selective_curve": sel_curve,
        "candidates_summary": {k: v["dev_metrics"] for k, v in candidates.items()},
        "dev_calibrated_metrics": compute_metrics(y_dev, final_dev_probs),
    }
    joblib.dump(bundle, OUT_DIR / "meta_v2_bundle.joblib")
    logger.info(
        "Stage 4 WINNER=%s | temp=%.4f | mult_applied=%s (%s) | dev F1=%.4f -> ECE=%.4f | rec_thr=%.2f",
        best_name, temp, mult_applied, chosen_mult,
        bundle["dev_calibrated_metrics"]["macro_f1"],
        bundle["dev_calibrated_metrics"]["ece"],
        rec_thr,
    )
    flush_log(logger)
    return bundle


def predict_meta_v2(
    bundle: dict[str, Any],
    X_df: pd.DataFrame,
    logits_a: np.ndarray,
    logits_b: np.ndarray,
) -> np.ndarray:
    X_np = X_df[bundle["feature_columns"]].to_numpy(dtype=np.float32)
    name = bundle["best_meta_name"]
    w = float(bundle["weight_a"])
    m1_lg = w * logits_a + (1.0 - w) * logits_b

    if name == "M1_weighted_blend":
        raw_lg = m1_lg
    elif name == "M2_logreg":
        X_sc = bundle["scaler"].transform(X_np)
        raw_lg = np.log(np.clip(bundle["m2_logreg"].predict_proba(X_sc), 1e-7, 1.0))
    elif name == "M3_lightgbm":
        raw_lg = np.log(np.clip(bundle["m3_lightgbm"].predict_proba(X_np), 1e-7, 1.0))
    else:
        m3_lg = np.log(np.clip(bundle["m3_lightgbm"].predict_proba(X_np), 1e-7, 1.0))
        alpha = float(bundle["alpha_m1"])
        raw_lg = alpha * m1_lg + (1.0 - alpha) * m3_lg

    return apply_temp_and_mult(
        raw_lg,
        temperature=float(bundle["temperature"]),
        multipliers=bundle["class_multipliers"] if bundle.get("multipliers_applied") else None,
    )


# ---------------------------------------------------------------------------
# Stage 5: RQ4 (n=1000), Final Single-Shot Eval, Latency & Report
# ---------------------------------------------------------------------------
def benchmark_inference_latency(
    best_fold_a_dir: str,
    df_sample: pd.DataFrame,
    n_folds_a: int,
    n_folds_b: int,
    logger: logging.Logger,
) -> dict[str, Any]:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    sub = df_sample.iloc[:20].copy().reset_index(drop=True)
    tok = AutoTokenizer.from_pretrained(best_fold_a_dir, local_files_only=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    ds = HalluDataset(sub, tok, max_length=512, min_context_tokens=220, has_labels=False)

    lat: dict[str, Any] = {}
    for dev in (["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"]):
        free_gpu()
        mod = AutoModelForSequenceClassification.from_pretrained(best_fold_a_dir, local_files_only=True).eval()
        use_bf16 = dev == "cuda" and torch.cuda.is_bf16_supported()
        if dev == "cuda":
            mod = mod.to(dtype=torch.bfloat16 if use_bf16 else torch.float32, device="cuda")
        # Warmup
        _ = predict_logits_batched(mod, ds, pad_id, batch_size=1, use_bf16=use_bf16)
        t0 = time.perf_counter()
        _ = predict_logits_batched(mod, ds, pad_id, batch_size=1, use_bf16=use_bf16)
        per_sample_ms = round(((time.perf_counter() - t0) * 1000.0) / len(sub), 2)
        lat[f"fast_commercial_{dev}_ms"] = per_sample_ms
        lat[f"max_accuracy_{dev}_est_ms"] = round(per_sample_ms * (n_folds_a + n_folds_b * 0.7), 2)
        del mod
        free_gpu()

    logger.info("Stage 5 Latency benchmark: %s", json.dumps(lat))
    return lat


def run_rq4_external_vietps(logger: logging.Logger) -> dict[str, Any]:
    out_json = OUT_DIR / "external_vietps_n1000.json"
    if out_json.exists():
        logger.info("Stage 5 RQ4: Using existing %s", out_json)
        return json.loads(out_json.read_text(encoding="utf-8"))

    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "eval_external_vietps.py"),
        "--gpu-subset-n",
        "1000",
        "--out-path",
        str(out_json),
    ]
    logger.info("Stage 5 RQ4: Running %s", " ".join(cmd))
    flush_log(logger)
    try:
        proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=1800)
        if proc.returncode == 0 and out_json.exists():
            data = json.loads(out_json.read_text(encoding="utf-8"))
            logger.info("Stage 5 RQ4 completed successfully.")
            return data
        logger.warning("Stage 5 RQ4 returned code=%d stderr=%s", proc.returncode, proc.stderr[-500:])
        return {"error": proc.stderr[-500:]}
    except Exception as exc:
        logger.warning("Stage 5 RQ4 failed: %s", exc)
        return {"error": str(exc)}


def write_final_report(
    metrics_payload: dict[str, Any],
    df_test: pd.DataFrame,
    v2_test_probs: np.ndarray,
    logger: logging.Logger,
) -> None:
    metrics_path = OUT_DIR / "v2_commercial_metrics.json"
    report_path = OUT_DIR / "v2_commercial_report.md"

    y_test = np.array([LABEL2ID[x] for x in df_test["label"]], dtype=np.int64)
    y_pred = np.argmax(v2_test_probs, axis=1)
    confs = np.max(v2_test_probs, axis=1)
    err_indices = np.where(y_pred != y_test)[0]
    # Top 10 highest-confidence errors for guardrail diagnosis
    err_sorted = sorted(err_indices.tolist(), key=lambda i: float(confs[i]), reverse=True)[:10]
    top_errors: list[dict[str, Any]] = []
    for idx in err_sorted:
        row = df_test.iloc[idx]
        top_errors.append(
            {
                "id": str(row.get("id", idx)),
                "true_label": LABELS[int(y_test[idx])],
                "pred_label": LABELS[int(y_pred[idx])],
                "confidence": round(float(confs[idx]), 4),
                "context_snippet": str(row["context"])[:180].replace("\n", " "),
                "response_snippet": str(row["response"])[:180].replace("\n", " "),
            }
        )
    metrics_payload["top_10_errors_p1_test"] = top_errors
    metrics_path.write_text(json.dumps(metrics_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    v1_t = (metrics_payload.get("v1_baseline") or {}).get("p1_test_frozen") or {}
    ba_t = metrics_payload["p1_test"]["backbone_a"]
    bb_t = metrics_payload["p1_test"]["backbone_b"]
    v2_t = metrics_payload["p1_test"]["v2_stacking"]

    v1_s = (metrics_payload.get("v1_baseline") or {}).get("business_stress_v1a_prod") or {}
    ba_s = metrics_payload["business_stress_test"]["backbone_a"]
    bb_s = metrics_payload["business_stress_test"]["backbone_b"]
    v2_s = metrics_payload["business_stress_test"]["v2_stacking"]

    lat = metrics_payload.get("latency", {})
    rec_thr = metrics_payload["meta_v2"]["recommended_auto_threshold"]
    sel_curve = metrics_payload["meta_v2"]["dev_selective_curve"]

    lines = [
        "# Báo cáo Nghiệm thu Huấn luyện V2 Thương mại (ViHallu PRO)",
        f"- **Thời điểm hoàn tất (UTC):** `{datetime.now(timezone.utc).isoformat()}`",
        f"- **Backbone A:** `{metrics_payload['backbones']['A']['model_name']}` ({metrics_payload['backbones']['A']['n_splits']}-Fold OOF)",
        f"- **Backbone B:** `{metrics_payload['backbones']['B']['model_name']}` ({metrics_payload['backbones']['B']['n_splits']}-Fold OOF)",
        f"- **Meta-Learner chọn lọc (trên P1 Dev):** `{metrics_payload['meta_v2']['best_meta_name']}` (Temperature = `{metrics_payload['meta_v2']['temperature']}`)",
        "",
        "## 1. So sánh trực diện trên P1 Test (n = 1.050)",
        "| Mô hình | Macro-F1 | Accuracy | F1-NO | F1-INT | F1-EXT | ECE |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| V1 (`b2_evidence`, frozen) | {v1_t.get('macro_f1', 0.7906):.4f} | {v1_t.get('accuracy', 0.7895):.4f} | {(v1_t.get('per_class_f1') or {}).get('no', 0.8496):.4f} | {(v1_t.get('per_class_f1') or {}).get('intrinsic', 0.7544):.4f} | {(v1_t.get('per_class_f1') or {}).get('extrinsic', 0.7679):.4f} | {v1_t.get('ece', 0.0303):.4f} |",
        f"| Backbone A (mDeBERTa-v3 OOF Ens) | {ba_t['macro_f1']:.4f} | {ba_t['accuracy']:.4f} | {ba_t['per_class_f1']['no']:.4f} | {ba_t['per_class_f1']['intrinsic']:.4f} | {ba_t['per_class_f1']['extrinsic']:.4f} | {ba_t['ece']:.4f} |",
        f"| Backbone B ({metrics_payload['backbones']['B']['tag']} OOF Ens) | {bb_t['macro_f1']:.4f} | {bb_t['accuracy']:.4f} | {bb_t['per_class_f1']['no']:.4f} | {bb_t['per_class_f1']['intrinsic']:.4f} | {bb_t['per_class_f1']['extrinsic']:.4f} | {bb_t['ece']:.4f} |",
        f"| **Ensemble Stacking V2** | **{v2_t['macro_f1']:.4f}** | **{v2_t['accuracy']:.4f}** | **{v2_t['per_class_f1']['no']:.4f}** | **{v2_t['per_class_f1']['intrinsic']:.4f}** | **{v2_t['per_class_f1']['extrinsic']:.4f}** | **{v2_t['ece']:.4f}** |",
        "",
        "## 2. So sánh trên Business Stress Test (n = 48)",
        "| Mô hình | Macro-F1 | Accuracy | F1-NO | F1-INT | F1-EXT |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
        f"| V1 Production v1A | {v1_s.get('macro_f1', 1.0):.4f} | {v1_s.get('accuracy', 1.0):.4f} | {(v1_s.get('f1_per_label') or {}).get('no', 1.0):.4f} | {(v1_s.get('f1_per_label') or {}).get('intrinsic', 1.0):.4f} | {(v1_s.get('f1_per_label') or {}).get('extrinsic', 1.0):.4f} |",
        f"| Backbone A | {ba_s['macro_f1']:.4f} | {ba_s['accuracy']:.4f} | {ba_s['per_class_f1']['no']:.4f} | {ba_s['per_class_f1']['intrinsic']:.4f} | {ba_s['per_class_f1']['extrinsic']:.4f} |",
        f"| Backbone B | {bb_s['macro_f1']:.4f} | {bb_s['accuracy']:.4f} | {bb_s['per_class_f1']['no']:.4f} | {bb_s['per_class_f1']['intrinsic']:.4f} | {bb_s['per_class_f1']['extrinsic']:.4f} |",
        f"| **Ensemble Stacking V2** | **{v2_s['macro_f1']:.4f}** | **{v2_s['accuracy']:.4f}** | **{v2_s['per_class_f1']['no']:.4f}** | **{v2_s['per_class_f1']['intrinsic']:.4f}** | **{v2_s['per_class_f1']['extrinsic']:.4f}** |",
        "",
        "## 3. Ma trận nhầm lẫn 3×3 (P1 Test — V2 vs V1)",
        f"- **V2 Stacking (`[no, intrinsic, extrinsic]`):** `{v2_t['confusion_matrix']}`",
        f"- **V1 Frozen (`[no, intrinsic, extrinsic]`):** `{v1_t.get('confusion_matrix')}`",
        "",
        "## 4. Đường cong Selective Prediction (trên P1 Dev) & Đề xuất ngưỡng",
        "| Ngưỡng (`auto_decision_threshold`) | Độ phủ Tự chốt | Độ chính xác Tự chốt | Số mẫu tự chốt |",
        "| :---: | :---: | :---: | :---: |",
    ]
    for r in sel_curve:
        lines.append(f"| {r['threshold']:.2f} | {r['coverage']*100:.1f}% | {r['selective_accuracy']*100:.2f}% | {r['auto_count']} |")
    lines.extend(
        [
            f"\n- **Ngưỡng thương mại đề xuất (`auto_decision_threshold`):** `{rec_thr:.2f}`",
            "",
            "## 5. Tốc độ suy luận & Khuyến nghị triển khai cổng 8055",
            f"- **Fast Commercial (Best Fold Backbone A + Meta V2):** GPU `{lat.get('fast_commercial_cuda_ms', 'N/A')} ms/mẫu` | CPU `{lat.get('fast_commercial_cpu_ms', 'N/A')} ms/mẫu`",
            f"- **Max Accuracy (Full Ensemble A+B + Meta V2):** GPU ước tính `{lat.get('max_accuracy_cuda_est_ms', 'N/A')} ms/mẫu` | CPU ước tính `{lat.get('max_accuracy_cpu_est_ms', 'N/A')} ms/mẫu`",
            "- **Khuyến nghị:** Dùng **Fast Commercial** cho kiểm tra thời gian thực (`/verify` trên cổng 8055 để giữ độ trễ thấp < 150ms và tiết kiệm VRAM 4GB), dùng **Max Accuracy** cho chế độ kiểm tra hàng loạt hoặc đánh giá định lượng.",
            "",
            "## 6. Top 10 ca lỗi độ tin cậy cao của V2 trên P1 Test",
            "| ID | Nhãn thật | Dự đoán | Độ tin cậy | Văn bản (trích đoạn) |",
            "| :--- | :---: | :---: | :---: | :--- |",
        ]
    )
    for e in top_errors:
        lines.append(f"| `{e['id']}` | `{e['true_label']}` | `{e['pred_label']}` | {e['confidence']:.4f} | {e['response_snippet']} |")

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Stage 5: Wrote final report to %s and %s", report_path, metrics_path)
    flush_log(logger)


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="ViHallu Commercial V2 Overnight Training Pipeline")
    parser.add_argument("--stage", default="all", choices=["smoke", "all"])
    args = parser.parse_args()

    logger = setup_logger()
    logger.info("========== START VIHALLU V2 COMMERCIAL PIPELINE (stage=%s) ==========", args.stage)
    if not torch.cuda.is_available():
        logger.error("CUDA is NOT available! Stopping immediately.")
        sys.exit(2)

    bf16_ok = bool(torch.cuda.is_bf16_supported())
    logger.info("GPU=%s | BF16=%s | PyTorch=%s", torch.cuda.get_device_name(0), bf16_ok, torch.__version__)

    # Stage 0
    df_train, df_dev, df_test, df_stress, stage0_audit = prepare_stage0_data(logger)
    bb_b_tag, bb_b_name, bb_b_maxlen = resolve_backbone_b(logger)
    v1_baseline = record_v1_baseline(logger)

    # Stage 1: 2-step smoke test
    smoke = run_smoke_test(df_train, logger)
    if args.stage == "smoke":
        logger.info("Smoke test completed successfully. Exiting (--stage smoke).")
        return

    # Stage 2A: Backbone A (mDeBERTa-v3 — NEVER fp16; use smoke-verified precision & batch config)
    sum_a = train_kfold_backbone(
        tag="backbone_a_mdeberta",
        model_name=BACKBONE_A_NAME,
        df_train=df_train,
        df_dev=df_dev,
        df_test=df_test,
        df_stress=df_stress,
        n_splits=int(smoke["chosen_folds_backbone_a"]),
        max_length=512,
        learning_rate=1.5e-5,
        num_epochs=4,
        use_bf16=bool(smoke["bf16"]),
        use_fp16=False,
        optim_name=str(smoke["optim"]),
        train_batch_size=int(smoke.get("train_batch_size", 1)),
        grad_accum=int(smoke.get("grad_accum", 16)),
        use_pyvi=False,
        logger=logger,
    )

    # Stage 2B: Backbone B (3-Fold OOF)
    sum_b = train_kfold_backbone(
        tag=f"backbone_b_{bb_b_tag}",
        model_name=bb_b_name,
        df_train=df_train,
        df_dev=df_dev,
        df_test=df_test,
        df_stress=df_stress,
        n_splits=3,
        max_length=bb_b_maxlen,
        learning_rate=2.0e-5,
        num_epochs=4,
        use_bf16=bf16_ok,
        use_fp16=not bf16_ok,
        optim_name=str(smoke["optim"]),
        train_batch_size=int(smoke.get("train_batch_size", 1)),
        grad_accum=int(smoke.get("grad_accum", 16)),
        use_pyvi=(bb_b_tag == "phobert"),
        logger=logger,
    )

    # Load saved logits
    dir_a = OUT_DIR / "backbone_a_mdeberta"
    dir_b = OUT_DIR / f"backbone_b_{bb_b_tag}"
    la_oof, la_dev, la_test, la_stress = [np.load(dir_a / f"{s}_logits.npy") for s in ("oof", "dev", "test", "stress")]
    lb_oof, lb_dev, lb_test, lb_stress = [np.load(dir_b / f"{s}_logits.npy") for s in ("oof", "dev", "test", "stress")]

    # Stage 3: Evidence Features
    X_oof = extract_evidence_features_for_split("train_oof", df_train, la_oof, lb_oof, logger)
    X_dev = extract_evidence_features_for_split("p1_dev", df_dev, la_dev, lb_dev, logger)
    X_test = extract_evidence_features_for_split("p1_test", df_test, la_test, lb_test, logger)
    X_stress = extract_evidence_features_for_split("business_stress_test", df_stress, la_stress, lb_stress, logger)

    # Stage 4: Meta-Stacking V2 + Calibration + Thresholds (ONLY on OOF & p1_dev)
    y_oof = np.array([LABEL2ID[x] for x in df_train["label"]], dtype=np.int64)
    groups_oof = df_train["group_id"].astype(str).to_numpy()
    y_dev = np.array([LABEL2ID[x] for x in df_dev["label"]], dtype=np.int64)
    bundle = train_meta_stacking(
        X_oof, y_oof, groups_oof, X_dev, y_dev, la_dev, lb_dev, la_oof, lb_oof, logger
    )

    # Stage 5: Single-shot Final Evaluation on p1_test & business_stress_test + RQ4 + Latency
    y_test = np.array([LABEL2ID[x] for x in df_test["label"]], dtype=np.int64)
    y_stress = np.array([LABEL2ID[x] for x in df_stress["label"]], dtype=np.int64)

    v2_test_probs = predict_meta_v2(bundle, X_test, la_test, lb_test)
    v2_stress_probs = predict_meta_v2(bundle, X_stress, la_stress, lb_stress)

    latency = benchmark_inference_latency(
        sum_a["best_fold_dir"], df_test, sum_a["n_splits"], sum_b["n_splits"], logger
    )
    rq4_data = run_rq4_external_vietps(logger)

    payload = {
        "stage0_audit": stage0_audit,
        "smoke_test": smoke,
        "v1_baseline": v1_baseline,
        "backbones": {
            "A": {"tag": sum_a["tag"], "model_name": sum_a["model_name"], "n_splits": sum_a["n_splits"], "oof_metrics": sum_a["oof_metrics"], "dev_metrics": sum_a["dev_ensemble_metrics"], "best_fold_dir": sum_a["best_fold_dir"]},
            "B": {"tag": sum_b["tag"], "model_name": sum_b["model_name"], "n_splits": sum_b["n_splits"], "oof_metrics": sum_b["oof_metrics"], "dev_metrics": sum_b["dev_ensemble_metrics"], "best_fold_dir": sum_b["best_fold_dir"]},
        },
        "meta_v2": {
            "best_meta_name": bundle["best_meta_name"],
            "temperature": bundle["temperature"],
            "class_multipliers": bundle["class_multipliers"],
            "multipliers_applied": bundle["multipliers_applied"],
            "recommended_auto_threshold": bundle["recommended_auto_threshold"],
            "dev_selective_curve": bundle["dev_selective_curve"],
            "candidates_summary": bundle["candidates_summary"],
            "dev_calibrated_metrics": bundle["dev_calibrated_metrics"],
        },
        "p1_test": {
            "backbone_a": compute_metrics(y_test, softmax(la_test, axis=1)),
            "backbone_b": compute_metrics(y_test, softmax(lb_test, axis=1)),
            "v2_stacking": compute_metrics(y_test, v2_test_probs),
        },
        "business_stress_test": {
            "backbone_a": compute_metrics(y_stress, softmax(la_stress, axis=1)),
            "backbone_b": compute_metrics(y_stress, softmax(lb_stress, axis=1)),
            "v2_stacking": compute_metrics(y_stress, v2_stress_probs),
        },
        "latency": latency,
        "rq4_external_vietps": rq4_data,
    }
    write_final_report(payload, df_test, v2_test_probs, logger)
    logger.info("========== COMPLETED VIHALLU V2 COMMERCIAL PIPELINE ==========")
    flush_log(logger)


if __name__ == "__main__":
    main()
