"""NLI signal extraction for Evidence-Aware B2 (GPU cross-encoder + CPU heuristic mode).

On Colab T4 GPU, `NLISignalExtractor(model_name="MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7")`
runs real multilingual NLI cross-encoder inference over `(evidence_sentence, claim)` pairs.
On local CPU (Stage 1 / production lightweight mode), `extract_nli_features(...)` runs purely
on CPU without downloading any Hugging Face weights.
"""
from __future__ import annotations

from typing import Any

from engine.src.claim_splitter import ClaimSplitter
from engine.src.hybrid_retriever import HybridRetriever
from engine.src.symbolic_extractor import FastSymbolicExtractor
from src.features.similarity import extract_similarity_features


def extract_nli_features(
    context: str,
    prompt: str,
    response: str,
) -> dict[str, float]:
    """Fast CPU NLI proxy features (`entailment`, `neutral`, `contradiction`) per sample."""
    splitter = ClaimSplitter()
    retriever = HybridRetriever()
    symbolic = FastSymbolicExtractor()

    claims = splitter.split(response)
    retriever.index(context)
    if not claims:
        return {
            "nli_entailment_max": 0.5,
            "nli_contradiction_max": 0.0,
            "nli_neutral_max": 0.5,
            "nli_contradiction_mean": 0.0,
            "nli_entailment_min": 0.5,
        }

    ent_scores: list[float] = []
    con_scores: list[float] = []
    neu_scores: list[float] = []

    for claim in claims:
        evidences = retriever.retrieve(claim.contextualized_text, top_k=2)
        ev_texts = [ev.text for ev in evidences] if evidences else [context]
        ev_text = " ".join(ev_texts)
        sim = extract_similarity_features(ev_text, prompt, claim.text)
        sig = symbolic.extract(claim.text, ev_texts, full_context=context)

        contra = 0.05
        if sig.numeric_mismatch:
            contra += 0.42
        if sig.date_mismatch:
            contra += 0.35
        if sig.currency_mismatch:
            contra += 0.30
        if sig.negation_flip:
            contra += 0.40
        contra = min(0.96, contra)

        neutral = min(
            0.94,
            0.12 + 0.55 * sim["novel_token_ratio"] + 0.14 * min(3, len(sig.unmatched_entities)),
        )
        if contra >= 0.45:
            neutral *= 0.45

        entail = max(
            0.02,
            min(0.95, 0.72 * sim["unigram_coverage"] + 0.28 * sim["max_sent_sim"] - 0.55 * contra),
        )

        total = max(1e-6, entail + contra + neutral)
        ent_scores.append(entail / total)
        con_scores.append(contra / total)
        neu_scores.append(neutral / total)

    return {
        "nli_entailment_max": round(max(ent_scores), 4),
        "nli_entailment_min": round(min(ent_scores), 4),
        "nli_contradiction_max": round(max(con_scores), 4),
        "nli_contradiction_mean": round(sum(con_scores) / len(con_scores), 4),
        "nli_neutral_max": round(max(neu_scores), 4),
    }


class NLISignalExtractor:
    """Batch NLI extractor supporting real HF Cross-Encoder on GPU or fast CPU fallback."""

    def __init__(self, model_name: str | None = None, device: str = "cpu") -> None:
        self.model_name = model_name
        self.device = device
        self._tokenizer: Any = None
        self._model: Any = None
        self._label_idx: dict[str, int] = {}

    def _ensure_model(self) -> None:
        if self._model is not None or not self.model_name:
            return
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self._model.to(self.device)
        self._model.eval()
        id2label = getattr(self._model.config, "id2label", {})
        for idx, name in id2label.items():
            low = str(name).lower()
            if "entail" in low:
                self._label_idx["entailment"] = int(idx)
            elif "contra" in low:
                self._label_idx["contradiction"] = int(idx)
            elif "neut" in low:
                self._label_idx["neutral"] = int(idx)

    def extract_batch(
        self,
        contexts: list[str],
        prompts: list[str],
        responses: list[str],
        *,
        batch_size: int = 16,
    ) -> list[dict[str, float]]:
        if not self.model_name:
            return [extract_nli_features(c, p, r) for c, p, r in zip(contexts, prompts, responses)]

        import torch

        self._ensure_model()
        splitter = ClaimSplitter()
        retriever = HybridRetriever()

        results: list[dict[str, float]] = []
        idx_e = self._label_idx.get("entailment", 0)
        idx_n = self._label_idx.get("neutral", 1)
        idx_c = self._label_idx.get("contradiction", 2)

        for ctx, _prm, rsp in zip(contexts, prompts, responses):
            claims = splitter.split(rsp)
            retriever.index(ctx)
            pairs = []
            for claim in claims or []:
                evs = retriever.retrieve(claim.contextualized_text, top_k=2)
                premise = " ".join(ev.text for ev in evs) if evs else ctx[:1200]
                pairs.append((premise, claim.text))
            if not pairs:
                pairs = [(ctx[:1200], rsp[:512])]

            ent_list: list[float] = []
            con_list: list[float] = []
            neu_list: list[float] = []
            for start in range(0, len(pairs), batch_size):
                chunk = pairs[start : start + batch_size]
                enc = self._tokenizer(
                    [p[0] for p in chunk],
                    [p[1] for p in chunk],
                    truncation=True,
                    max_length=384,
                    padding=True,
                    return_tensors="pt",
                )
                enc = {k: v.to(self.device) for k, v in enc.items()}
                with torch.no_grad():
                    probs = torch.softmax(self._model(**enc).logits, dim=-1).cpu().tolist()
                for row in probs:
                    ent_list.append(float(row[idx_e]))
                    neu_list.append(float(row[idx_n]))
                    con_list.append(float(row[idx_c]))

            results.append(
                {
                    "nli_entailment_max": round(max(ent_list), 4),
                    "nli_entailment_min": round(min(ent_list), 4),
                    "nli_contradiction_max": round(max(con_list), 4),
                    "nli_contradiction_mean": round(sum(con_list) / len(con_list), 4),
                    "nli_neutral_max": round(max(neu_list), 4),
                }
            )
        return results
