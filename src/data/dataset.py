"""Dataset loader with Smart Truncation for PhoBERT-base-v2 (256) and XLM-R-base (512).

Smart Truncation guarantees that `Prompt` and `Response` tokens are ALWAYS preserved
in full (up to a generous safety budget) while only the tail of long `Context` passages
is truncated to stay within the encoder's `max_length`.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.data.preprocess import LABEL2ID, clean_dataframe


_SPECIAL_PROBE_CACHE: dict[tuple[int, bool], list[int]] = {}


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
        return _compat_prepare_for_model(tokenizer, 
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


@dataclass(frozen=True)
class SmartTruncationConfig:
    model_name: str = "FacebookAI/xlm-roberta-base"
    max_length: int = 512
    max_prompt_tokens: int = 64
    max_response_tokens: int = 160
    min_context_tokens: int = 64

    @classmethod
    def for_phobert(cls) -> SmartTruncationConfig:
        return cls(
            model_name="vinai/phobert-base-v2",
            max_length=256,
            max_prompt_tokens=48,
            max_response_tokens=96,
            min_context_tokens=96,
        )

    @classmethod
    def for_xlmr(cls) -> SmartTruncationConfig:
        return cls(
            model_name="FacebookAI/xlm-roberta-base",
            max_length=512,
            max_prompt_tokens=80,
            max_response_tokens=160,
            min_context_tokens=220,
        )


def smart_truncate_pair(
    tokenizer: Any,
    context: str,
    prompt: str,
    response: str,
    cfg: SmartTruncationConfig,
) -> dict[str, list[int]]:
    """Encode `(prompt + response, context)` preserving Prompt & Response tokens first.

    Uses the tokenizer's native special tokens (`cls_token_id`, `sep_token_id`) so it
    works seamlessly for both PhoBERT (RoBERTa-style `<s> ... </s></s> ... </s>`) and
    XLM-RoBERTa (`<s> ... </s></s> ... </s>`).
    """
    pr_text = f"PRM: {prompt.strip()} \nRSP: {response.strip()}"
    ctx_text = f"CTX: {context.strip()}"

    pr_ids: list[int] = tokenizer.encode(pr_text, add_special_tokens=False)
    ctx_ids: list[int] = tokenizer.encode(ctx_text, add_special_tokens=False)

    num_special = tokenizer.num_special_tokens_to_add(pair=True)
    budget = max(16, cfg.max_length - num_special)

    # Cap prompt+response only if it would starve context below min_context_tokens
    max_pr = max(32, budget - cfg.min_context_tokens)
    if len(pr_ids) > max_pr:
        pr_ids = pr_ids[:max_pr]

    remaining_for_ctx = max(0, budget - len(pr_ids))
    if len(ctx_ids) > remaining_for_ctx:
        ctx_ids = ctx_ids[:remaining_for_ctx]

    encoded = _compat_prepare_for_model(tokenizer, 
        pr_ids,
        ctx_ids,
        truncation=False,
        max_length=cfg.max_length,
        return_attention_mask=True,
    )
    return {
        "input_ids": list(encoded["input_ids"]),
        "attention_mask": list(encoded["attention_mask"]),
    }


def load_split_dataframes(
    protocol: str = "P1",
    splits_dir: Path = Path("data/splits"),
) -> dict[str, pd.DataFrame]:
    """Load frozen P0 or P1 CSV splits."""
    proto = protocol.upper()
    if proto == "P0":
        return {
            "train": clean_dataframe(pd.read_csv(splits_dir / "p0_train.csv"), require_label=True),
            "val": clean_dataframe(pd.read_csv(splits_dir / "p0_val.csv"), require_label=True),
        }
    if proto == "P1":
        return {
            "train": clean_dataframe(pd.read_csv(splits_dir / "p1_train.csv"), require_label=True),
            "dev": clean_dataframe(pd.read_csv(splits_dir / "p1_dev.csv"), require_label=True),
            "test": clean_dataframe(pd.read_csv(splits_dir / "p1_test.csv"), require_label=True),
        }
    raise ValueError(f"Unknown protocol {protocol!r}. Expected 'P0' or 'P1'.")


class ViHalluTorchDataset:
    """PyTorch-compatible Dataset applying Smart Truncation on-the-fly."""

    def __init__(
        self,
        df: pd.DataFrame,
        tokenizer: Any,
        cfg: SmartTruncationConfig,
        *,
        include_labels: bool = True,
    ) -> None:
        self.contexts = df["context"].fillna("").astype(str).tolist()
        self.prompts = df["prompt"].fillna("").astype(str).tolist()
        self.responses = df["response"].fillna("").astype(str).tolist()
        self.labels = (
            [LABEL2ID[str(lbl).strip().lower()] for lbl in df["label"].tolist()]
            if include_labels and "label" in df.columns
            else None
        )
        self.tokenizer = tokenizer
        self.cfg = cfg

    def __len__(self) -> int:
        return len(self.contexts)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item: dict[str, Any] = smart_truncate_pair(
            self.tokenizer,
            self.contexts[idx],
            self.prompts[idx],
            self.responses[idx],
            self.cfg,
        )
        if self.labels is not None:
            item["labels"] = self.labels[idx]
        return item
