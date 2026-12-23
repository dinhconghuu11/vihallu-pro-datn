"""Real ModelRegistry & Inference Engine for ViHallu Enterprise v2.0 (CPU/GPU-ready, ZERO Mock).

Loads real trained checkpoints from `outputs/models/` ONCE on initialization:
- Default: `b0_tfidf_svm` (`outputs/models/b0_tfidf_svm/model.joblib`)
- Auto-discovers `b1_phobert`, `b1_xlmr`, `b2_evidence` as soon as checkpoints exist.

Combines real model probabilities with `ClaimSplitter`, `HybridRetriever`,
`FastSymbolicExtractor`, and evidence similarity/NLI extractors to produce exact
`char_span` citations on raw unnormalized text and locked 5-step NFKC `context_hash`.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import joblib
import numpy as np

from contracts.schemas import (
    ClaimResult,
    ClassProbabilities,
    EvidenceSpan,
    GuardrailVerdict,
    HallucinationLabel,
    PolicyConfig,
    SymbolicSignals,
    VerifyRequest,
    VerifyResponse,
)
from engine.src.claim_splitter import ClaimSplitter, split_sentences_with_spans
from engine.src.hybrid_retriever import HybridRetriever
from engine.src.symbolic_extractor import FastSymbolicExtractor
from engine.src.text_norm import compute_context_hash
from engine.src.verdict import (
    TemperatureCalibrator,
    aggregate_verdict,
    build_rewrite_hint,
    classify_claim,
    resolve_thresholds,
)
from src.data.preprocess import LABELS, format_single_text
from src.features.entities import extract_entity_features
from src.features.nli import extract_nli_features
from src.features.similarity import extract_similarity_features

_WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent


@dataclass
class LoadedModelEntry:
    model_id: str
    display_name: str
    stage: str
    kind: str  # "sklearn_pipeline" | "hf_encoder" | "b2_fusion"
    checkpoint_path: Path
    artifact: Any
    temperature: float = 1.0
    metrics: dict[str, Any] | None = None


def _probs_tuple_to_schema(p_no: float, p_int: float, p_ext: float) -> ClassProbabilities:
    p_no = max(0.0, float(p_no))
    p_int = max(0.0, float(p_int))
    p_ext = max(0.0, float(p_ext))
    total = p_no + p_int + p_ext
    if total <= 0.0:
        return ClassProbabilities(no=1.0, intrinsic=0.0, extrinsic=0.0)
    r_no = round(p_no / total, 6)
    r_int = round(p_int / total, 6)
    r_ext = round(max(0.0, min(1.0, 1.0 - r_no - r_int)), 6)
    return ClassProbabilities(
        no=min(1.0, max(0.0, r_no)),
        intrinsic=min(1.0, max(0.0, r_int)),
        extrinsic=min(1.0, max(0.0, r_ext)),
    )


class ModelRegistry:
    """Singleton-style registry that loads real trained checkpoints ONCE at startup."""

    def __init__(
        self,
        models_dir: Path | None = None,
        comparison_path: Path | None = None,
        default_model_id: str = "b0_tfidf_svm",
    ) -> None:
        self.models_dir = models_dir or (_WORKSPACE_ROOT / "outputs" / "models")
        self.comparison_path = comparison_path or (_WORKSPACE_ROOT / "experiments" / "model_comparison.json")
        self.default_model_id = default_model_id
        self._models: dict[str, LoadedModelEntry] = {}

        self._splitter = ClaimSplitter()
        self._retriever = HybridRetriever()
        self._symbolic = FastSymbolicExtractor()

        self.load_all()

    def load_all(self) -> None:
        """Scan `outputs/models/` and eagerly load every available checkpoint once."""
        self._models.clear()
        if not self.models_dir.exists():
            return

        for child in sorted(self.models_dir.iterdir()):
            if not child.is_dir():
                continue
            model_id = child.name
            cfg_path = child / "config.json"
            metrics_path = child / "metrics.json"
            cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
            metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else None
            display_name = str(cfg.get("display_name", model_id))
            stage = str(cfg.get("stage", model_id.split("_")[0].upper()))

            joblib_path = child / "model.joblib"
            hf_best_dir = child / "best"

            if joblib_path.exists():
                loaded = joblib.load(joblib_path)
                if isinstance(loaded, dict) and "meta_classifier" in loaded:
                    self._models[model_id] = LoadedModelEntry(
                        model_id=model_id,
                        display_name=display_name,
                        stage=stage,
                        kind="b2_fusion",
                        checkpoint_path=joblib_path,
                        artifact=loaded,
                        temperature=float(loaded.get("temperature", 1.0)),
                        metrics=metrics,
                    )
                else:
                    self._models[model_id] = LoadedModelEntry(
                        model_id=model_id,
                        display_name=display_name,
                        stage=stage,
                        kind="sklearn_pipeline",
                        checkpoint_path=joblib_path,
                        artifact=loaded,
                        temperature=1.0,
                        metrics=metrics,
                    )
            elif hf_best_dir.exists() and (hf_best_dir / "config.json").exists():
                # Register HF B1 checkpoint lazily on first predict so CPU startup stays fast
                self._models[model_id] = LoadedModelEntry(
                    model_id=model_id,
                    display_name=display_name,
                    stage=stage,
                    kind="hf_encoder",
                    checkpoint_path=hf_best_dir,
                    artifact={"model_dir": child, "loaded": None},
                    temperature=1.0,
                    metrics=metrics,
                )

    @property
    def loaded_model_ids(self) -> list[str]:
        return list(self._models.keys())

    def resolve_model_id(self, requested: str | None = None) -> str:
        if requested and requested in self._models:
            return requested
        if self.default_model_id in self._models:
            return self.default_model_id
        if self._models:
            return next(iter(self._models.keys()))
        raise RuntimeError(
            f"No trained model checkpoints found in {self.models_dir}. "
            "Run `python -m src.models.tfidf_svm` first to train B0."
        )

    def predict_proba_batch(
        self,
        contexts: list[str],
        prompts: list[str],
        responses: list[str],
        *,
        model_id: str | None = None,
    ) -> tuple[str, np.ndarray]:
        """Return `(resolved_model_id, probs_array[N, 3])` in canonical `[no, intrinsic, extrinsic]` order."""
        resolved_id = self.resolve_model_id(model_id)
        entry = self._models[resolved_id]

        if entry.kind == "sklearn_pipeline":
            pipe = entry.artifact
            texts = [format_single_text(c, p, r) for c, p, r in zip(contexts, prompts, responses)]
            raw_probs = pipe.predict_proba(texts)
            classes = list(pipe.named_steps["clf"].classes_)
            order = [classes.index(lbl) for lbl in LABELS]
            aligned = np.asarray(raw_probs[:, order], dtype=np.float64)
            return resolved_id, aligned

        if entry.kind == "hf_encoder":
            import pandas as pd
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            from src.data.dataset import SmartTruncationConfig, ViHalluTorchDataset
            from src.models.encoder_classifier import _build_trunc_cfg

            cached = entry.artifact.get("loaded")
            if cached is None:
                best_dir = str(entry.checkpoint_path)
                tokenizer = AutoTokenizer.from_pretrained(best_dir, local_files_only=True)
                model = AutoModelForSequenceClassification.from_pretrained(
                    best_dir, local_files_only=True
                )
                model.to("cpu")
                model.eval()
                cfg_file = entry.checkpoint_path.parent / "config.json"
                if cfg_file.exists():
                    trunc_cfg = _build_trunc_cfg(json.loads(cfg_file.read_text(encoding="utf-8")))
                else:
                    trunc_cfg = SmartTruncationConfig(model_name=best_dir, max_length=512)
                cached = (tokenizer, model, trunc_cfg)
                entry.artifact["loaded"] = cached

            tokenizer, model, trunc_cfg = cached
            df = pd.DataFrame({"context": contexts, "prompt": prompts, "response": responses})
            ds = ViHalluTorchDataset(df, tokenizer, trunc_cfg, include_labels=False)
            all_probs: list[np.ndarray] = []
            pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
            for start in range(0, len(ds), 16):
                items = [ds[i] for i in range(start, min(len(ds), start + 16))]
                max_len = max(len(x["input_ids"]) for x in items)
                input_ids = [x["input_ids"] + [pad_id] * (max_len - len(x["input_ids"])) for x in items]
                attn = [x["attention_mask"] + [0] * (max_len - len(x["attention_mask"])) for x in items]
                with torch.no_grad():
                    logits = model(
                        input_ids=torch.tensor(input_ids, dtype=torch.long),
                        attention_mask=torch.tensor(attn, dtype=torch.long),
                    ).logits
                    all_probs.append(torch.softmax(logits, dim=-1).numpy())
            probs = np.vstack(all_probs) if all_probs else np.zeros((0, 3), dtype=np.float64)
            return resolved_id, np.asarray(probs, dtype=np.float64)

        if entry.kind == "b2_fusion":
            from src.models.evidence_aware import apply_temperature_scaling

            bundle = entry.artifact
            base_dir = Path(bundle["base_b1_dir"])
            base_id = base_dir.name
            if base_id in self._models:
                _, b1_probs = self.predict_proba_batch(contexts, prompts, responses, model_id=base_id)
            else:
                _, b1_probs = self.predict_proba_batch(contexts, prompts, responses, model_id=self.default_model_id)

            rows = []
            for idx, (ctx, prm, rsp) in enumerate(zip(contexts, prompts, responses)):
                sim = extract_similarity_features(ctx, prm, rsp)
                nli = extract_nli_features(ctx, prm, rsp)
                ent = extract_entity_features(ctx, rsp)
                feat_map: dict[str, float] = {
                    "b1_prob_no": float(b1_probs[idx, 0]),
                    "b1_prob_intrinsic": float(b1_probs[idx, 1]),
                    "b1_prob_extrinsic": float(b1_probs[idx, 2]),
                    **sim,
                    **nli,
                    **{k: float(v) for k, v in ent.items() if k != "new_entities"},
                }
                rows.append([feat_map.get(col, 0.0) for col in bundle["feature_columns"]])

            X = np.asarray(rows, dtype=np.float32)
            raw_probs = bundle["meta_classifier"].predict_proba(X)
            calibrated = apply_temperature_scaling(raw_probs, float(bundle.get("temperature", 1.0)))
            return resolved_id, np.asarray(calibrated, dtype=np.float64)

        raise ValueError(f"Unsupported model entry kind: {entry.kind}")

    def list_models_catalog(self) -> dict[str, Any]:
        """Combine `experiments/model_comparison.json` with live loaded checkpoints."""
        if self.comparison_path.exists():
            catalog = json.loads(self.comparison_path.read_text(encoding="utf-8"))
        else:
            catalog = {"models": []}

        loaded_set = set(self._models.keys())
        seen_ids: set[str] = set()
        for item in catalog.get("models", []):
            mid = item.get("model_id")
            if mid:
                seen_ids.add(mid)
                item["loaded_in_memory"] = mid in loaded_set
                item["is_default"] = mid == self.default_model_id
                if mid in self._models:
                    item["status"] = "ready"

        for mid, entry in self._models.items():
            if mid not in seen_ids:
                catalog.setdefault("models", []).append(
                    {
                        "model_id": mid,
                        "display_name": entry.display_name,
                        "stage": entry.stage,
                        "status": "ready",
                        "loaded_in_memory": True,
                        "is_default": mid == self.default_model_id,
                        "latency_ms": entry.metrics.get("latency_ms") if entry.metrics else None,
                        "model_size_mb": entry.metrics.get("model_size_mb") if entry.metrics else None,
                        "p0_val": entry.metrics.get("p0_val") if entry.metrics else None,
                        "p1_dev": entry.metrics.get("p1_dev") if entry.metrics else None,
                        "p1_test": entry.metrics.get("p1_test") if entry.metrics else None,
                    }
                )

        catalog["active_default_model"] = self.resolve_model_id() if self._models else None
        catalog["available_model_ids"] = self.loaded_model_ids

        b2_dir = self.models_dir / "b2_evidence"
        ablation_path = b2_dir / "ablation_report.json"
        temp_path = b2_dir / "temperature.json"
        if ablation_path.exists():
            catalog["ablation_report"] = json.loads(ablation_path.read_text(encoding="utf-8"))
        if temp_path.exists():
            catalog["temperature_scaling"] = json.loads(temp_path.read_text(encoding="utf-8"))
        return catalog

    def verify_detailed(
        self,
        request: VerifyRequest,
        *,
        model_id: str | None = None,
    ) -> tuple[VerifyResponse, dict[str, Any]]:
        """Run real model inference + claim-level evidence retrieval + symbolic signals."""
        t0 = time.perf_counter()
        requested_model = model_id or (request.model_version if request.model_version in self._models else None)
        resolved_id, doc_probs_arr = self.predict_proba_batch(
            [request.context],
            [request.prompt],
            [request.response],
            model_id=requested_model,
        )
        doc_p_no, doc_p_int, doc_p_ext = (
            float(doc_probs_arr[0, 0]),
            float(doc_probs_arr[0, 1]),
            float(doc_probs_arr[0, 2]),
        )

        # Claim splitting & sentence-level hybrid retrieval on RAW UNNORMALIZED text
        retriever = HybridRetriever()
        retriever.index(request.context)
        split_claims = self._splitter.split(request.response)
        tau_intrinsic, tau_extrinsic = resolve_thresholds(request.policy)
        calibrator = TemperatureCalibrator(temperature=1.0)

        # Score each claim with the REAL trained model on (top_evidence_context, prompt, claim_text)
        claim_evidences: list[list[EvidenceSpan]] = []
        claim_contexts: list[str] = []
        claim_texts: list[str] = []
        for sc in split_claims:
            evs = retriever.retrieve(sc.contextualized_text, top_k=3)
            claim_evidences.append(evs)
            ev_text = " ".join(ev.text for ev in evs) if evs else request.context
            claim_contexts.append(ev_text)
            claim_texts.append(sc.text)

        if claim_texts:
            _, claim_probs_mat = self.predict_proba_batch(
                claim_contexts,
                [request.prompt] * len(claim_texts),
                claim_texts,
                model_id=resolved_id,
            )
        else:
            claim_probs_mat = np.zeros((0, 3), dtype=np.float64)

        claim_results: list[ClaimResult] = []
        all_new_entities: list[str] = []
        agg_symbolic = {
            "numeric_mismatch": False,
            "date_mismatch": False,
            "currency_mismatch": False,
            "negation_flip": False,
        }

        for idx, sc in enumerate(split_claims):
            evs = claim_evidences[idx]
            ev_texts = [ev.text for ev in evs] if evs else [request.context]
            sig = self._symbolic.extract(sc.text, ev_texts, full_context=request.context)

            if sig.numeric_mismatch:
                agg_symbolic["numeric_mismatch"] = True
            if sig.date_mismatch:
                agg_symbolic["date_mismatch"] = True
            if sig.currency_mismatch:
                agg_symbolic["currency_mismatch"] = True
            if sig.negation_flip:
                agg_symbolic["negation_flip"] = True
            for ent in sig.unmatched_entities:
                if ent not in all_new_entities:
                    all_new_entities.append(ent)

            # Blend real claim-level + document-level model probabilities (65% claim / 35% doc)
            # and combine with deterministic symbolic signals (currency/numeric/date/negation)
            c_no = 0.65 * float(claim_probs_mat[idx, 0]) + 0.35 * doc_p_no
            c_int = 0.65 * float(claim_probs_mat[idx, 1]) + 0.35 * doc_p_int
            c_ext = 0.65 * float(claim_probs_mat[idx, 2]) + 0.35 * doc_p_ext

            if sig.numeric_mismatch or sig.date_mismatch or sig.currency_mismatch or sig.negation_flip:
                c_int = max(c_int + 0.25, 0.72)
                c_no = min(c_no, 0.15)
                c_ext = min(c_ext, 0.13)
            elif sig.unmatched_entities and c_int < tau_intrinsic:
                c_ext = max(c_ext + 0.15, 0.58)
                c_no = max(0.02, c_no - 0.12)

            probs = calibrator.calibrate_probabilities(_probs_tuple_to_schema(c_no, c_int, c_ext))
            label = classify_claim(probs, tau_intrinsic, tau_extrinsic)
            hint = (
                build_rewrite_hint(sc.text, label, sig, evs)
                if request.options.return_rewrite_hint
                else None
            )

            claim_results.append(
                ClaimResult(
                    claim_index=sc.claim_index,
                    claim_text=sc.text,
                    char_span=sc.char_span,
                    label=label,
                    probabilities=probs,
                    evidence_spans=evs if request.options.return_evidence_spans else [],
                    symbolic_signals=sig,
                    rewrite_hint=hint,
                )
            )

        # Document-level decision anchored to real model probabilities + policy thresholds
        doc_probs = _probs_tuple_to_schema(doc_p_no, doc_p_int, doc_p_ext)
        claim_decision = aggregate_verdict(claim_results, request.policy)

        # Combine real model document decision with claim-level policy thresholds
        if doc_probs.intrinsic >= tau_intrinsic or claim_decision.verdict == GuardrailVerdict.BLOCK_INTRINSIC:
            verdict = GuardrailVerdict.BLOCK_INTRINSIC
            overall_label = HallucinationLabel.INTRINSIC
            confidence = max(doc_probs.intrinsic, claim_decision.probabilities.intrinsic)
        elif doc_probs.extrinsic >= tau_extrinsic or claim_decision.verdict == GuardrailVerdict.WARN_EXTRINSIC:
            verdict = GuardrailVerdict.WARN_EXTRINSIC
            overall_label = HallucinationLabel.EXTRINSIC
            confidence = max(doc_probs.extrinsic, claim_decision.probabilities.extrinsic)
        else:
            verdict = GuardrailVerdict.PASS
            overall_label = HallucinationLabel.NO
            confidence = doc_probs.no

        # Evidence signals (similarity, NLI contradiction score, new entities, symbolic)
        sim_feats = extract_similarity_features(request.context, request.prompt, request.response)
        nli_feats = extract_nli_features(request.context, request.prompt, request.response)
        evidence_signals = {
            "contradiction_score": round(
                max(nli_feats["nli_contradiction_max"], doc_probs.intrinsic), 4
            ),
            "entailment_score": round(nli_feats["nli_entailment_max"], 4),
            "neutral_score": round(nli_feats["nli_neutral_max"], 4),
            "semantic_similarity": sim_feats["semantic_similarity"],
            "unigram_coverage": sim_feats["unigram_coverage"],
            "novel_token_ratio": sim_feats["novel_token_ratio"],
            "new_entities": all_new_entities,
            "symbolic_signals": {
                **agg_symbolic,
                "unmatched_entities": all_new_entities,
            },
        }

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        verify_response = VerifyResponse(
            request_id=uuid4(),
            verdict=verdict,
            overall_label=overall_label,
            confidence=round(min(1.0, max(0.0, float(confidence))), 6),
            probabilities=doc_probs,
            claims=claim_results,
            model_version=resolved_id,
            context_hash=compute_context_hash(request.context),
            latency_ms=latency_ms,
            cache_hit=False,
            created_at=datetime.now(timezone.utc),
        )
        return verify_response, evidence_signals


class RealInferenceEngine:
    """`InferenceEngineProtocol` adapter backed strictly by `ModelRegistry` (zero mocks)."""

    def __init__(self, registry: ModelRegistry | None = None) -> None:
        self.registry = registry or ModelRegistry()
        self.model_version = self.registry.resolve_model_id()

    def verify(self, request: VerifyRequest) -> VerifyResponse:
        resp, _ = self.registry.verify_detailed(request)
        return resp

    def health_check(self) -> dict[str, Any]:
        return {
            "status": "ready" if self.registry.loaded_model_ids else "degraded",
            "mode": "real_model_registry",
            "device": "cpu",
            "default_model": self.model_version,
            "loaded_models": self.registry.loaded_model_ids,
        }
