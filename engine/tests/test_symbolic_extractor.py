"""Tests for FastSymbolicExtractor: accuracy and < 2 ms CPU latency requirement."""
from __future__ import annotations

import statistics
import time

from engine.src.symbolic_extractor import FastSymbolicExtractor


def test_currency_normalization_equivalence_and_mismatch() -> None:
    ext = FastSymbolicExtractor()
    evidence = ["Phí thường niên gói doanh nghiệp là 1.500.000đ mỗi năm."]

    # Equivalent Vietnamese currency notations -> no mismatch
    for claim in (
        "Phí thường niên gói doanh nghiệp là 1,5 triệu mỗi năm.",
        "Phí thường niên gói doanh nghiệp là 1.5tr mỗi năm.",
        "Phí thường niên gói doanh nghiệp là 1.500.000 VNĐ mỗi năm.",
    ):
        sig = ext.extract(claim, evidence)
        assert sig.currency_mismatch is False, f"Unexpected mismatch for: {claim}"

    # Contradictory currency -> mismatch
    sig_bad = ext.extract("Phí thường niên gói doanh nghiệp là 2,5 triệu mỗi năm.", evidence)
    assert sig_bad.currency_mismatch is True


def test_date_normalization_equivalence_and_mismatch() -> None:
    ext = FastSymbolicExtractor()
    evidence = ["Chính sách mới có hiệu lực từ ngày 15 tháng 3 năm 2026."]

    sig_eq_1 = ext.extract("Chính sách mới có hiệu lực từ 15/03/2026.", evidence)
    sig_eq_2 = ext.extract("Chính sách mới có hiệu lực từ 2026-03-15.", evidence)
    assert sig_eq_1.date_mismatch is False
    assert sig_eq_2.date_mismatch is False

    sig_bad = ext.extract("Chính sách mới có hiệu lực từ 20/04/2026.", evidence)
    assert sig_bad.date_mismatch is True


def test_percentage_and_numeric_mismatch() -> None:
    ext = FastSymbolicExtractor()
    evidence = ["Lãi suất ưu đãi là 12.5% trong thời hạn 15 ngày."]

    sig_ok = ext.extract("Lãi suất ưu đãi là 12,5% trong thời hạn 15 ngày.", evidence)
    assert sig_ok.numeric_mismatch is False

    sig_pct_bad = ext.extract("Lãi suất ưu đãi là 18.5% trong thời hạn 15 ngày.", evidence)
    assert sig_pct_bad.numeric_mismatch is True

    sig_num_bad = ext.extract("Lãi suất ưu đãi là 12.5% trong thời hạn 30 ngày.", evidence)
    assert sig_num_bad.numeric_mismatch is True


def test_negation_and_limitation_flip() -> None:
    ext = FastSymbolicExtractor()

    # Negation dropped
    sig1 = ext.extract(
        "Chính sách này áp dụng cho khách hàng cá nhân.",
        ["Chính sách này không áp dụng cho khách hàng cá nhân."],
    )
    assert sig1.negation_flip is True

    # Upper vs lower bound swap (`tối đa` <-> `tối thiểu`)
    sig2 = ext.extract(
        "Hạn mức rút tiền tối thiểu là 5 triệu đồng mỗi ngày.",
        ["Hạn mức rút tiền tối đa là 5 triệu đồng mỗi ngày."],
    )
    assert sig2.negation_flip is True

    # Free vs Paid (`miễn phí` <-> `thu phí`)
    sig3 = ext.extract(
        "Ngân hàng thu phí chuyển khoản nội bộ.",
        ["Ngân hàng miễn phí chuyển khoản nội bộ."],
    )
    assert sig3.negation_flip is True

    # Same polarity -> no flip
    sig_same = ext.extract(
        "Chính sách này ngoại trừ nhóm khách hàng VIP.",
        ["Chính sách này ngoại trừ nhóm khách hàng VIP."],
    )
    assert sig_same.negation_flip is False


def test_unmatched_entities_detection() -> None:
    ext = FastSymbolicExtractor()
    context = "Ngân hàng Vietcombank áp dụng gói ưu đãi tại TP. HCM theo Nghị định 15/2026/NĐ-CP."
    claim = "Ngân hàng Techcombank phối hợp với VNPT triển khai gói SKU-9999 tại Đà Nẵng."

    sig = ext.extract(claim, [context], full_context=context)
    joined_lower = " ".join(sig.unmatched_entities).lower()
    assert "techcombank" in joined_lower or "vnpt" in joined_lower or "sku-9999" in joined_lower
    assert len(sig.unmatched_entities) >= 2


def test_symbolic_extractor_latency_under_2ms() -> None:
    ext = FastSymbolicExtractor()
    evidence = [
        "Theo Điều 2.1 Nghị định 15/2026/NĐ-CP tại TP. HCM, mức phí là 1.500.000đ và lãi suất 12.5%.",
        "Chính sách có hiệu lực từ ngày 15 tháng 3 năm 2026 và tối đa không quá 30 ngày xử lý.",
        "Miễn phí chuyển khoản nội bộ, ngoại trừ giao dịch quốc tế qua SWIFT.",
    ]
    claim = (
        "Theo Điều 2.1 tại TP. HCM, mức phí là 1,5 triệu, lãi suất 12,5% "
        "áp dụng từ 15/03/2026 với thời gian xử lý tối đa 30 ngày."
    )

    # Warm-up
    ext.extract(claim, evidence)

    durations_ms: list[float] = []
    reported_ms: list[float] = []
    for _ in range(100):
        t0 = time.perf_counter()
        sig = ext.extract(claim, evidence)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        durations_ms.append(elapsed_ms)
        reported_ms.append(sig.latency_ms)

    avg_ms = statistics.mean(durations_ms)
    p95_ms = sorted(durations_ms)[94]
    p95_reported_ms = sorted(reported_ms)[94]
    assert avg_ms < 2.0, f"Average symbolic latency too high: {avg_ms:.3f} ms"
    assert p95_ms < 2.0, f"P95 symbolic latency too high: {p95_ms:.3f} ms"
    assert p95_reported_ms < 2.0, f"P95 reported symbolic latency too high: {p95_reported_ms:.3f} ms"
