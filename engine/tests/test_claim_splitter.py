"""Tests for Vietnamese ClaimSplitter: char_span accuracy, abbreviations, and anaphora."""
from __future__ import annotations

from engine.src.claim_splitter import ClaimSplitter


def test_preserve_vietnamese_abbreviations_legal_and_numbers() -> None:
    splitter = ClaimSplitter()
    response = (
        "Theo Điều 2.1 và Khoản 3.a Nghị định 15/2026/NĐ-CP tại TP. HCM, "
        "mức phí là 1.500.000đ với lãi suất 12.5%. "
        "Đơn vị này áp dụng chính sách từ ngày 15.03.2026."
    )

    claims = splitter.split(response)
    assert len(claims) == 2

    assert "TP. HCM" in claims[0].text
    assert "Điều 2.1" in claims[0].text
    assert "Khoản 3.a" in claims[0].text
    assert "NĐ-CP" in claims[0].text
    assert "1.500.000đ" in claims[0].text
    assert "12.5%" in claims[0].text
    assert "15.03.2026" in claims[1].text

    # 100% exact char_span match on original unmodified string
    for c in claims:
        s, e = c.char_span
        assert response[s:e] == c.text


def test_anaphora_context_carryover_preserves_original_span() -> None:
    splitter = ClaimSplitter()
    response = (
        "Ngân hàng Vietcombank triển khai gói vay mới tại TP. HCM. "
        "Đơn vị này miễn phí phạt trả nợ trước hạn. "
        "Tuy nhiên, họ chỉ áp dụng cho khách hàng mở thẻ trước 15/03/2026. "
        "Ông ấy đã ký quyết định phê duyệt."
    )

    claims = splitter.split(response)
    assert len(claims) == 4

    assert claims[0].has_anaphora is False
    assert claims[0].contextualized_text == claims[0].text

    # Claims 1, 2, 3 open with anaphoric references -> carry preceding sentence context
    for idx in (1, 2, 3):
        assert claims[idx].has_anaphora is True
        assert claims[idx].antecedent_text == claims[idx - 1].text
        assert claims[idx - 1].text in claims[idx].contextualized_text
        assert claims[idx].text in claims[idx].contextualized_text

    # Exact char_span must STILL slice the original atomic claim (NOT contextualized_text)
    for c in claims:
        s, e = c.char_span
        assert response[s:e] == c.text


def test_multiline_vietnamese_char_span_exactness() -> None:
    splitter = ClaimSplitter()
    response = (
        "  1. Quy định tại Điều 2.1 Nghị định 15/2026/NĐ-CP:\r\n"
        "   - Mức phí chuyển khoản tại TP. HCM là 1.500.000đ; lãi suất là 12.5%.\n"
        "\n"
        "2. PGS. TS. Nguyễn Văn A xác nhận chính sách này có hiệu lực ngay!  \n"
        "Họ không thu thêm phụ phí ngoài biểu phí v.v."
    )

    claims = splitter.split(response)
    assert len(claims) >= 4
    # Must not emit orphan list number like "1." or "2."
    assert all(c.text not in {"1.", "2."} for c in claims)

    for idx, c in enumerate(claims):
        assert c.claim_index == idx
        s, e = c.char_span
        assert 0 <= s < e <= len(response)
        assert response[s:e] == c.text
