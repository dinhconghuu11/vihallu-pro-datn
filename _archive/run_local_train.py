import inspect, json, re, subprocess, sys
from pathlib import Path
import torch
from transformers import Trainer, TrainingArguments

assert torch.cuda.is_available(), "Chua nhan GPU CUDA! Kiem tra lai Buoc 1."
print("GPU san sang:", torch.cuda.get_device_name(0))

# 1. Va tuong thich transformers v5 + toi uu 4GB VRAM cho encoder_classifier.py
enc = Path("src/models/encoder_classifier.py")
code = enc.read_text(encoding="utf-8")
ta_p = inspect.signature(TrainingArguments.__init__).parameters
tr_p = inspect.signature(Trainer.__init__).parameters

if "warmup_ratio" not in ta_p:
    code = re.sub(r"\bwarmup_ratio\s*=", "warmup_steps=", code)
if "evaluation_strategy" not in ta_p:
    code = re.sub(r"\bevaluation_strategy\s*=", "eval_strategy=", code)
if "tokenizer" not in tr_p and "processing_class" in tr_p:
    code = re.sub(r"(WeightedTrainer\([\s\S]*?)\btokenizer\s*=", r"\1processing_class=", code)

extra = []
if "gradient_checkpointing=" not in code:
    extra.append("gradient_checkpointing=True,")
if "optim=" not in code:
    extra.append('optim="adafactor",')
if "fp16=" not in code:
    extra.append("fp16=torch.cuda.is_available(),")
if extra:
    code = re.sub(
        r'^(\s*)(report_to\s*=)',
        lambda m: "".join(f"{m.group(1)}{e}\n" for e in extra) + m.group(0),
        code,
        count=1,
        flags=re.MULTILINE,
    )
enc.write_text(code, encoding="utf-8")

# 2. Tao config toi uu cho RTX 3050 4GB (giu nguyen effective batch size = 32)
cfg = json.loads(Path("configs/b1_xlmr.json").read_text(encoding="utf-8"))
cfg["per_device_train_batch_size"] = 2
cfg["gradient_accumulation_steps"] = 16
cfg["per_device_eval_batch_size"] = 4
local_cfg = Path("configs/b1_xlmr_local4gb.json")
local_cfg.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

# 3. Chay lan luot B1 (XLM-R) roi B2 (Evidence-Aware + Ablation)
print("\n=== [1/2] TRAIN B1: XLM-RoBERTa-base (P1) ===")
subprocess.run([sys.executable, "-m", "src.models.encoder_classifier", "--cfg", str(local_cfg), "--protocol", "P1"], check=True)

print("\n=== [2/2] TRAIN B2: Evidence-Aware + Ablation ===")
subprocess.run([sys.executable, "-m", "src.models.evidence_aware", "--cfg", "configs/b2_evidence.json", "--gpu-extractors"], check=True)

print("\n[HOAN TAT] Da train xong B1 + B2 ngay tai C:\\DATN CGIANG!")
