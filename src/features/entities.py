"""Entity, numeric, date, currency, and negation symbolic feature extraction for B2."""
from __future__ import annotations

import re
from typing import Any

from engine.src.symbolic_extractor import FastSymbolicExtractor

_NUM_RE = re.compile(r"\b\d+(?:[.,]\d+)?%?\b")


def extract_entity_features(context: str, response: str) -> dict[str, Any]:
    """Extract symbolic mismatch booleans + entity/number overlap ratios on CPU."""
    extractor = FastSymbolicExtractor()
    sig = extractor.extract(response, [context], full_context=context)

    ctx_nums = set(_NUM_RE.findall(context or ""))
    rsp_nums = set(_NUM_RE.findall(response or ""))
    if rsp_nums:
        num_overlap = len(rsp_nums & ctx_nums) / len(rsp_nums)
    else:
        num_overlap = 1.0

    unmatched = list(sig.unmatched_entities)
    return {
        "numeric_mismatch": float(sig.numeric_mismatch),
        "date_mismatch": float(sig.date_mismatch),
        "currency_mismatch": float(sig.currency_mismatch),
        "negation_flip": float(sig.negation_flip),
        "unmatched_entity_count": float(len(unmatched)),
        "number_overlap_ratio": round(num_overlap, 4),
        "symbolic_conflict_count": float(
            int(sig.numeric_mismatch)
            + int(sig.date_mismatch)
            + int(sig.currency_mismatch)
            + int(sig.negation_flip)
        ),
        "new_entities": unmatched,
    }


class EntityFeatureExtractor:
    """Batch extractor producing numeric feature dicts + raw `new_entities` list."""

    NUMERIC_KEYS: tuple[str, ...] = (
        "numeric_mismatch",
        "date_mismatch",
        "currency_mismatch",
        "negation_flip",
        "unmatched_entity_count",
        "number_overlap_ratio",
        "symbolic_conflict_count",
    )

    def extract_batch(
        self,
        contexts: list[str],
        responses: list[str],
    ) -> list[dict[str, float]]:
        out: list[dict[str, float]] = []
        for ctx, rsp in zip(contexts, responses):
            feats = extract_entity_features(ctx, rsp)
            out.append({k: float(feats[k]) for k in self.NUMERIC_KEYS})
        return out
