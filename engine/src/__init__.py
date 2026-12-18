"""Public exports for `engine.src` (ViHallu Enterprise v2.0 AI Engine)."""
from __future__ import annotations

import sys
from pathlib import Path

# Allow importing `contracts.schemas` whether invoked from repo root or `engine/`.
_WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(_WORKSPACE_ROOT))

from engine.src.batcher import DynamicBatchEngine
from engine.src.claim_splitter import ClaimSplitter, SplitClaim, TextSpanSegment, split_sentences_with_spans
from engine.src.hybrid_retriever import (
    BiEncoderProtocol,
    HybridRetriever,
    LightweightBM25,
    LightweightLexicalBiEncoder,
    tokenize_vietnamese,
)
from engine.src.mock_engine import MockB0Engine
from engine.src.server import DEFAULT_PORT, app, create_app
from engine.src.symbolic_extractor import FastSymbolicExtractor
from engine.src.text_norm import compute_context_hash, normalize_for_hash, normalize_for_matching
from engine.src.verdict import (
    PRESET_THRESHOLDS,
    TemperatureCalibrator,
    VerdictDecision,
    aggregate_verdict,
    build_rewrite_hint,
    classify_claim,
    resolve_thresholds,
)

__all__ = [
    "BiEncoderProtocol",
    "ClaimSplitter",
    "DEFAULT_PORT",
    "DynamicBatchEngine",
    "FastSymbolicExtractor",
    "HybridRetriever",
    "LightweightBM25",
    "LightweightLexicalBiEncoder",
    "MockB0Engine",
    "PRESET_THRESHOLDS",
    "SplitClaim",
    "TemperatureCalibrator",
    "TextSpanSegment",
    "VerdictDecision",
    "aggregate_verdict",
    "app",
    "build_rewrite_hint",
    "classify_claim",
    "compute_context_hash",
    "create_app",
    "normalize_for_hash",
    "normalize_for_matching",
    "resolve_thresholds",
    "split_sentences_with_spans",
    "tokenize_vietnamese",
]
