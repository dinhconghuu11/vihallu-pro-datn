import re
from pathlib import Path

p = Path("src/data/dataset.py")
src = p.read_text(encoding="utf-8")

helper = '''_SPECIAL_PROBE_CACHE: dict[tuple[int, bool], list[int]] = {}


def _compat_prepare_for_model(
    tokenizer,
    ids,
    pair_ids=None,
    add_special_tokens=True,
    padding=False,
    truncation=False,
    max_length=None,
    stride=0,
    return_tensors=None,
    return_token_type_ids=None,
    return_attention_mask=None,
    **kwargs,
):
    if hasattr(tokenizer, "prepare_for_model"):
        return tokenizer.prepare_for_model(
            ids,
            pair_ids=pair_ids,
            add_special_tokens=add_special_tokens,
            padding=padding,
            truncation=truncation,
            max_length=max_length,
            stride=stride,
            return_tensors=return_tensors,
            return_token_type_ids=return_token_type_ids,
            return_attention_mask=return_attention_mask,
            **kwargs,
        )

    ids = list(ids)
    pair = list(pair_ids) if pair_ids is not None else None

    if add_special_tokens:
        key = (id(tokenizer), pair is not None)
        if key not in _SPECIAL_PROBE_CACHE:
            if pair is None:
                _SPECIAL_PROBE_CACHE[key] = list(tokenizer("", add_special_tokens=True)["input_ids"])
            else:
                _SPECIAL_PROBE_CACHE[key] = list(tokenizer("", "", add_special_tokens=True)["input_ids"])
        probe = _SPECIAL_PROBE_CACHE[key]
        n_special = len(probe)
    else:
        probe = []
        n_special = 0

    if truncation and max_length is not None:
        budget = max(int(max_length) - n_special, 0)
        if pair is None:
            ids = ids[:budget]
        else:
            overflow = len(ids) + len(pair) - budget
            if overflow > 0:
                if truncation == "only_first":
                    ids = ids[: max(len(ids) - overflow, 0)]
                elif truncation == "only_second":
                    pair = pair[: max(len(pair) - overflow, 0)]
                else:
                    for _ in range(overflow):
                        if len(ids) >= len(pair) and ids:
                            ids.pop()
                        elif pair:
                            pair.pop()

    if not add_special_tokens:
        input_ids = ids + (pair if pair is not None else [])
        token_type_ids = [0] * len(ids) + ([1] * len(pair) if pair is not None else [])
    elif pair is None:
        input_ids = ([probe[0]] + ids + probe[1:]) if len(probe) >= 2 else (ids + probe)
        token_type_ids = [0] * len(input_ids)
    else:
        if len(probe) == 4:
            input_ids = [probe[0]] + ids + [probe[1], probe[2]] + pair + [probe[3]]
            token_type_ids = [0] * len(input_ids)
        elif len(probe) == 3:
            input_ids = [probe[0]] + ids + [probe[1]] + pair + [probe[2]]
            token_type_ids = [0] * (len(ids) + 2) + [1] * (len(pair) + 1)
        else:
            input_ids = ids + pair
            token_type_ids = [0] * len(ids) + [1] * len(pair)

    attention_mask = [1] * len(input_ids)

    if padding == "max_length" and max_length is not None and len(input_ids) < int(max_length):
        pad_len = int(max_length) - len(input_ids)
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        input_ids = input_ids + [pad_id] * pad_len
        attention_mask = attention_mask + [0] * pad_len
        token_type_ids = token_type_ids + [0] * pad_len

    out = {"input_ids": input_ids}
    model_names = getattr(tokenizer, "model_input_names", []) or []
    if return_attention_mask is True or (return_attention_mask is None and ("attention_mask" in model_names or not model_names)):
        out["attention_mask"] = attention_mask
    if return_token_type_ids is True or (return_token_type_ids is None and "token_type_ids" in model_names):
        out["token_type_ids"] = token_type_ids

    if return_tensors == "pt":
        import torch
        out = {k: torch.tensor([v], dtype=torch.long) for k, v in out.items()}
    return out
'''

if "def _compat_prepare_for_model(" not in src:
    m = re.search(r"^(?:def |class |@dataclass)", src, re.MULTILINE)
    if m:
        src = src[: m.start()] + helper + "\n\n" + src[m.start() :]
    else:
        src = src + "\n\n" + helper

src = re.sub(r"\btokenizer\.prepare_for_model\(", "_compat_prepare_for_model(tokenizer, ", src)
p.write_text(src, encoding="utf-8")
print("[PATCH OK] Da va src/data/dataset.py")

# Smoke test 1 mau that qua ViHalluTorchDataset
import pandas as pd
from transformers import AutoTokenizer
from src.data.dataset import SmartTruncationConfig, ViHalluTorchDataset

tok = AutoTokenizer.from_pretrained("FacebookAI/xlm-roberta-base")
df = pd.DataFrame({
    "context": ["Truong A thanh lap nam 2007."],
    "prompt": ["Truong A thanh lap nam nao?"],
    "response": ["Truong A thanh lap nam 2017."],
    "label": ["intrinsic"],
})
ds = ViHalluTorchDataset(df, tok, SmartTruncationConfig.for_xlmr(), include_labels=True)
item = ds[0]
print("[TEST OK] keys:", list(item.keys()), "| len:", len(item["input_ids"]), "| first/last:", item["input_ids"][0], item["input_ids"][-1])

# Quet nhanh toan bo src/ xem con ham tokenizer cu nao khong
for pyf in Path("src").rglob("*.py"):
    txt = pyf.read_text(encoding="utf-8", errors="ignore")
    for bad in ("prepare_for_model", "build_inputs_with_special_tokens", "encode_plus", "truncate_sequences"):
        if f".{bad}(" in txt:
            print(f"[CANH BAO v5] {pyf} van con .{bad}(")
