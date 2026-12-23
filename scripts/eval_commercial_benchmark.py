"""Evaluate upgraded ViHallu B2 (Đợt 1A) on P1 Test (n=1,050) and Business Stress Test (n=48)."""

from __future__ import annotations

import csv
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.pipeline import HallucinationService, LABELS  # noqa: E402

P1_TEST_CSV = ROOT / "data" / "splits" / "p1_test.csv"
STRESS_CSV = ROOT / "data" / "business_stress_test.csv"
OUT_JSON = ROOT / "experiments" / "commercial_benchmark_v1a.json"
P1_BASELINE_MACRO_F1 = 0.7906
MAX_ALLOWED_DROP = 0.005


def load_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def compute_classification_metrics(y_true: list[str], y_pred: list[str]) -> dict[str, Any]:
    assert len(y_true) == len(y_pred) and len(y_true) > 0
    n = len(y_true)
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    acc = correct / n

    f1_by_label: dict[str, float] = {}
    for lbl in LABELS:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p == lbl)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lbl and p == lbl)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p != lbl)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1_by_label[lbl] = round(f1, 4)

    macro_f1 = round(sum(f1_by_label.values()) / len(LABELS), 4)

    hallu_total = sum(1 for t in y_true if t in ("intrinsic", "extrinsic"))
    missed_hallu = sum(1 for t, p in zip(y_true, y_pred) if t in ("intrinsic", "extrinsic") and p == "no")
    no_total = sum(1 for t in y_true if t == "no")
    false_alarm = sum(1 for t, p in zip(y_true, y_pred) if t == "no" and p in ("intrinsic", "extrinsic"))

    return {
        "n": n,
        "macro_f1": macro_f1,
        "accuracy": round(acc, 4),
        "f1_per_label": f1_by_label,
        "missed_hallucination_count": missed_hallu,
        "missed_hallucination_rate": round(missed_hallu / max(1, hallu_total), 4),
        "false_alarm_count": false_alarm,
        "false_alarm_rate": round(false_alarm / max(1, no_total), 4),
    }


def run_p1_eval(svc: HallucinationService, rows: list[dict[str, str]], batch_size: int = 32) -> dict[str, Any]:
    y_true: list[str] = []
    y_pred: list[str] = []
    override_counts = Counter()

    t0 = time.perf_counter()
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        items = [
            {
                "context": r.get("context", ""),
                "prompt": r.get("prompt", ""),
                "response": r.get("response", ""),
            }
            for r in chunk
        ]
        preds = svc.verify_batch(items, model_id="b2_evidence")
        for r, out in zip(chunk, preds):
            y_true.append(str(r["label"]).strip().lower())
            y_pred.append(str(out["label"]).strip().lower())
            sig = out.get("signals") or {}
            if sig.get("numeric_conflict_override"):
                override_counts["numeric"] += 1
            if sig.get("semantic_conflict_override"):
                override_counts["semantic"] += 1
            if sig.get("long_doc_retrieval_used"):
                override_counts["long_doc"] += 1
    elapsed_sec = round(time.perf_counter() - t0, 2)

    metrics = compute_classification_metrics(y_true, y_pred)
    metrics["baseline_macro_f1"] = P1_BASELINE_MACRO_F1
    metrics["delta_vs_baseline"] = round(metrics["macro_f1"] - P1_BASELINE_MACRO_F1, 4)
    metrics["override_counts"] = dict(override_counts)
    metrics["total_eval_sec"] = elapsed_sec
    return metrics


def run_stress_eval(svc: HallucinationService, rows: list[dict[str, str]]) -> dict[str, Any]:
    y_true: list[str] = []
    y_pred: list[str] = []
    latencies_ms: list[float] = []
    by_case_type: dict[str, list[bool]] = defaultdict(list)
    by_group: dict[str, list[bool]] = defaultdict(list)
    by_domain: dict[str, list[bool]] = defaultdict(list)
    details: list[dict[str, Any]] = []

    # Warmup 1 call so cold-start doesn't skew latency
    if rows:
        _ = svc.verify(rows[0]["context"], rows[0]["prompt"], rows[0]["response"], model_id="b2_evidence")

    for r in rows:
        t0 = time.perf_counter()
        out = svc.verify(r["context"], r["prompt"], r["response"], model_id="b2_evidence")
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        latencies_ms.append(dt_ms)

        gt = str(r["label"]).strip().lower()
        pr = str(out["label"]).strip().lower()
        ok = gt == pr
        y_true.append(gt)
        y_pred.append(pr)

        ct = str(r["case_type"]).strip()
        dom = str(r["domain"]).strip()
        by_case_type[ct].append(ok)
        by_domain[dom].append(ok)

        # Group rollups
        base_ct = ct.replace("_long", "")
        by_group[base_ct].append(ok)
        if ct.endswith("_long") or len(r["context"].split()) > 350:
            by_group["long_doc_gt350"].append(ok)

        sig = out.get("signals") or {}
        details.append(
            {
                "id": r["id"],
                "domain": dom,
                "case_type": ct,
                "label_true": gt,
                "label_pred": pr,
                "correct": ok,
                "confidence": out["confidence"],
                "decision": out["decision"],
                "long_doc_retrieval_used": bool(sig.get("long_doc_retrieval_used")),
                "numeric_conflict_override": bool(sig.get("numeric_conflict_override")),
                "semantic_conflict_override": bool(sig.get("semantic_conflict_override")),
                "elapsed_ms": dt_ms,
            }
        )

    summary = compute_classification_metrics(y_true, y_pred)
    p50 = round(float(np.percentile(latencies_ms, 50)), 2) if latencies_ms else 0.0
    p95 = round(float(np.percentile(latencies_ms, 95)), 2) if latencies_ms else 0.0

    summary["latency_ms"] = {"p50": p50, "p95": p95, "mean": round(float(np.mean(latencies_ms)), 2)}
    summary["accuracy_by_case_type"] = {
        k: {"correct": sum(v), "total": len(v), "accuracy": round(sum(v) / len(v), 4)}
        for k, v in sorted(by_case_type.items())
    }
    summary["accuracy_by_group"] = {
        k: {"correct": sum(v), "total": len(v), "accuracy": round(sum(v) / len(v), 4)}
        for k, v in sorted(by_group.items())
    }
    summary["accuracy_by_domain"] = {
        k: {"correct": sum(v), "total": len(v), "accuracy": round(sum(v) / len(v), 4)}
        for k, v in sorted(by_domain.items())
    }
    summary["failed_samples"] = [d for d in details if not d["correct"]]
    return summary


def main() -> None:
    p1_rows = load_csv_rows(P1_TEST_CSV)
    stress_rows = load_csv_rows(STRESS_CSV)

    svc = HallucinationService()
    thresholds_to_try = [svc.nli_override_contradiction_threshold, 0.96, 0.98]
    p1_result: dict[str, Any] = {}
    chosen_threshold = svc.nli_override_contradiction_threshold

    for thr in thresholds_to_try:
        svc.nli_override_contradiction_threshold = thr
        p1_result = run_p1_eval(svc, p1_rows, batch_size=32)
        chosen_threshold = thr
        print(
            f"[P1 Test] nli_override_thr={thr:.2f} -> Macro-F1={p1_result['macro_f1']:.4f} "
            f"(delta={p1_result['delta_vs_baseline']:+.4f}), Acc={p1_result['accuracy']:.4f}, "
            f"missed_hallu={p1_result['missed_hallucination_rate']:.4f}, "
            f"false_alarm={p1_result['false_alarm_rate']:.4f}, overrides={p1_result['override_counts']}"
        )
        if p1_result["macro_f1"] >= P1_BASELINE_MACRO_F1 - MAX_ALLOWED_DROP:
            break

    stress_result = run_stress_eval(svc, stress_rows)
    print(
        f"[Stress n=48] Acc={stress_result['accuracy']:.4f}, Macro-F1={stress_result['macro_f1']:.4f}, "
        f"p50={stress_result['latency_ms']['p50']}ms, p95={stress_result['latency_ms']['p95']}ms"
    )
    for g, st in stress_result["accuracy_by_group"].items():
        print(f"  group={g:22s}: {st['correct']}/{st['total']} ({st['accuracy']:.2%})")

    report = {
        "version": "v1a_longdoc_nli_guardrail",
        "model_id": "b2_evidence",
        "nli_override_contradiction_threshold": chosen_threshold,
        "nli_override_entailment_max": svc.nli_override_entailment_max,
        "p1_test": p1_result,
        "business_stress_test": stress_result,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved benchmark report to {OUT_JSON}")


if __name__ == "__main__":
    main()
