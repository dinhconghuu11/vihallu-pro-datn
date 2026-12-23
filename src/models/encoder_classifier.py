"""B1 Neural Encoder Classifier (`vinai/phobert-base-v2` & `FacebookAI/xlm-roberta-base`).

Designed for Google Colab T4 GPU execution (`notebooks/train_b1_b2_colab.ipynb`) with:
- Smart Truncation (`256` for PhoBERT-base-v2, `512` for XLM-R-base)
- Locked `seed=42`
- Balanced class weights in CrossEntropyLoss
- Checkpoint selection strictly by `val macro_f1`
- Exports best HF checkpoint + `config.json` + `label_map.json` + `metrics.json` + OOF probabilities
  for B2 Evidence-Aware fusion and automatic pickup by `ModelRegistry`.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.dataset import SmartTruncationConfig, ViHalluTorchDataset, load_split_dataframes
from src.data.preprocess import ID2LABEL, LABEL2ID, LABELS
from src.evaluation.metrics import compute_classification_metrics
from src.models.tfidf_svm import update_model_comparison


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _dir_size_mb(path: Path) -> float:
    total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return round(total / (1024 * 1024), 3)


def _build_trunc_cfg(cfg: dict[str, Any]) -> SmartTruncationConfig:
    model_name = str(cfg["model_name"])
    if "phobert" in model_name.lower():
        base = SmartTruncationConfig.for_phobert()
    else:
        base = SmartTruncationConfig.for_xlmr()
    return SmartTruncationConfig(
        model_name=model_name,
        max_length=int(cfg.get("max_length", base.max_length)),
        max_prompt_tokens=base.max_prompt_tokens,
        max_response_tokens=base.max_response_tokens,
        min_context_tokens=int(cfg.get("min_context_tokens", base.min_context_tokens)),
    )


def train_encoder(
    cfg_path: Path,
    *,
    protocol: str = "P1",
    splits_dir: Path = Path("data/splits"),
    experiments_dir: Path = Path("experiments"),
) -> dict[str, Any]:
    import torch
    import torch.nn as nn
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        Trainer,
        TrainingArguments,
    )

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    seed = int(cfg.get("seed", 42))
    set_global_seed(seed)

    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    trunc_cfg = _build_trunc_cfg(cfg)

    splits = load_split_dataframes(protocol, splits_dir)
    train_df = splits["train"]
    eval_df = splits["dev"] if protocol.upper() == "P1" else splits["val"]
    test_df = splits.get("test")

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
    train_ds = ViHalluTorchDataset(train_df, tokenizer, trunc_cfg, include_labels=True)
    eval_ds = ViHalluTorchDataset(eval_df, tokenizer, trunc_cfg, include_labels=True)
    test_ds = ViHalluTorchDataset(test_df, tokenizer, trunc_cfg, include_labels=True) if test_df is not None else None

    class_weights_tensor = None
    if cfg.get("use_class_weights", True):
        counts = np.array([(train_df["label"] == lbl).sum() for lbl in LABELS], dtype=float)
        weights = counts.sum() / (len(LABELS) * np.maximum(counts, 1.0))
        class_weights_tensor = torch.tensor(weights, dtype=torch.float32)

    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            logits = outputs.get("logits")
            if class_weights_tensor is not None:
                loss_fn = nn.CrossEntropyLoss(weight=class_weights_tensor.to(logits.device))
            else:
                loss_fn = nn.CrossEntropyLoss()
            loss = loss_fn(logits.view(-1, 3), labels.view(-1))
            return (loss, outputs) if return_outputs else loss

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        probs = torch.softmax(torch.tensor(logits), dim=-1).numpy()
        preds = [LABELS[i] for i in probs.argmax(axis=1)]
        trues = [LABELS[int(i)] for i in labels]
        m = compute_classification_metrics(trues, preds, probs=probs)
        return {
            "macro_f1": m["macro_f1"],
            "accuracy": m["accuracy"],
            "f1_no": m["per_class_f1"]["no"],
            "f1_intrinsic": m["per_class_f1"]["intrinsic"],
            "f1_extrinsic": m["per_class_f1"]["extrinsic"],
        }

    model = AutoModelForSequenceClassification.from_pretrained(
        cfg["model_name"],
        num_labels=len(LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    training_args = TrainingArguments(
        output_dir=str(out_dir / "runs"),
        learning_rate=float(cfg.get("learning_rate", 2e-5)),
        per_device_train_batch_size=int(cfg.get("per_device_train_batch_size", 16)),
        per_device_eval_batch_size=int(cfg.get("per_device_eval_batch_size", 32)),
        gradient_accumulation_steps=int(cfg.get("gradient_accumulation_steps", 1)),
        num_train_epochs=float(cfg.get("epochs", 5)),
        weight_decay=float(cfg.get("weight_decay", 0.01)),
        warmup_steps=float(cfg.get("warmup_ratio", 0.1)),
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        seed=seed,
        fp16=torch.cuda.is_available(),
        logging_steps=50,
        gradient_checkpointing=True,
        optim="adafactor",
        report_to="none",
    )

    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )

    trainer.train()

    best_dir = out_dir / "best"
    best_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(best_dir))
    tokenizer.save_pretrained(str(best_dir))

    # Save OOF dev & test logits/probabilities for B2 Evidence-Aware fusion
    dev_out = trainer.predict(eval_ds)
    dev_logits = np.asarray(dev_out.predictions, dtype=np.float32)
    dev_probs = torch.softmax(torch.tensor(dev_logits), dim=-1).numpy()
    dev_metrics = compute_classification_metrics(
        eval_df["label"].tolist(),
        [LABELS[i] for i in dev_probs.argmax(axis=1)],
        probs=dev_probs,
    )
    np.save(out_dir / "dev_logits.npy", dev_logits)
    np.save(out_dir / "dev_probs.npy", dev_probs)

    train_out = trainer.predict(train_ds)
    train_logits = np.asarray(train_out.predictions, dtype=np.float32)
    train_probs = torch.softmax(torch.tensor(train_logits), dim=-1).numpy()
    np.save(out_dir / "train_logits.npy", train_logits)
    np.save(out_dir / "train_probs.npy", train_probs)

    test_metrics = None
    if test_ds is not None and test_df is not None:
        t0 = time.perf_counter()
        test_out = trainer.predict(test_ds)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latency_ms = round(elapsed_ms / max(1, len(test_df)), 3)
        test_logits = np.asarray(test_out.predictions, dtype=np.float32)
        test_probs = torch.softmax(torch.tensor(test_logits), dim=-1).numpy()
        test_metrics = compute_classification_metrics(
            test_df["label"].tolist(),
            [LABELS[i] for i in test_probs.argmax(axis=1)],
            probs=test_probs,
        )
        np.save(out_dir / "test_logits.npy", test_logits)
        np.save(out_dir / "test_probs.npy", test_probs)
    else:
        latency_ms = 0.0

    size_mb = _dir_size_mb(best_dir)
    (out_dir / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "label_map.json").write_text(
        json.dumps({"labels": list(LABELS), "label2id": LABEL2ID, "id2label": ID2LABEL}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    summary: dict[str, Any] = {
        "model_id": cfg["model_id"],
        "display_name": cfg["display_name"],
        "stage": "B1",
        "status": "ready",
        "checkpoint_path": str(best_dir).replace("\\", "/"),
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "latency_ms": latency_ms,
        "model_size_mb": size_mb,
        "p0_val": dev_metrics if protocol.upper() == "P0" else None,
        "p1_dev": dev_metrics if protocol.upper() == "P1" else None,
        "p1_test": test_metrics if protocol.upper() == "P1" else None,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    update_model_comparison(experiments_dir / "model_comparison.json", summary)
    return summary


def predict_encoder_proba(
    model_dir: Path,
    contexts: list[str],
    prompts: list[str],
    responses: list[str],
    *,
    max_length: int = 512,
    batch_size: int = 16,
) -> np.ndarray:
    """Run inference using a saved Hugging Face B1 checkpoint directory."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    best_dir = model_dir / "best" if (model_dir / "best").exists() else model_dir
    tokenizer = AutoTokenizer.from_pretrained(str(best_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(best_dir))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()

    cfg_file = model_dir / "config.json"
    if cfg_file.exists():
        cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        trunc_cfg = _build_trunc_cfg(cfg)
    else:
        trunc_cfg = SmartTruncationConfig(model_name=str(best_dir), max_length=max_length)

    df = pd.DataFrame({"context": contexts, "prompt": prompts, "response": responses})
    ds = ViHalluTorchDataset(df, tokenizer, trunc_cfg, include_labels=False)
    all_probs: list[np.ndarray] = []

    for start in range(0, len(ds), batch_size):
        items = [ds[i] for i in range(start, min(len(ds), start + batch_size))]
        max_len = max(len(x["input_ids"]) for x in items)
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        input_ids = [x["input_ids"] + [pad_id] * (max_len - len(x["input_ids"])) for x in items]
        attn = [x["attention_mask"] + [0] * (max_len - len(x["attention_mask"])) for x in items]
        with torch.no_grad():
            logits = model(
                input_ids=torch.tensor(input_ids, dtype=torch.long, device=device),
                attention_mask=torch.tensor(attn, dtype=torch.long, device=device),
            ).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            all_probs.append(probs)

    return np.vstack(all_probs) if all_probs else np.zeros((0, 3), dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train/Eval B1 Encoder Classifier (PhoBERT / XLM-R).")
    parser.add_argument("--cfg", type=Path, required=True)
    parser.add_argument("--protocol", choices=["P0", "P1"], default="P1")
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--experiments-dir", type=Path, default=Path("experiments"))
    args = parser.parse_args()

    res = train_encoder(
        args.cfg,
        protocol=args.protocol,
        splits_dir=args.splits_dir,
        experiments_dir=args.experiments_dir,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
