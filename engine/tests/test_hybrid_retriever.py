"""Tests for HybridRetriever (BM25 unigram+bigram + BiEncoderProtocol + RRF k=60)."""
from __future__ import annotations

from typing import Sequence

from engine.src.hybrid_retriever import (
    BiEncoderProtocol,
    HybridRetriever,
    LightweightLexicalBiEncoder,
    tokenize_vietnamese,
)


def test_vietnamese_tokenizer_preserves_numbers_skus_and_creates_bigrams() -> None:
    text = "Mã sản phẩm SKU-88421 theo 15/2026/NĐ-CP có giá 1.500.000đ và lãi suất 12.5%."
    tokens = tokenize_vietnamese(text, include_bigrams=True)

    assert "sku-88421" in tokens
    assert "15/2026/nđ-cp" in tokens
    assert "1.500.000đ" in tokens
    assert "12.5%" in tokens
    # Syllable bigrams
    assert "sản_phẩm" in tokens
    assert "lãi_suất" in tokens


def test_hybrid_retriever_top3_and_exact_char_spans() -> None:
    context = (
        "Điều 1.1 quy định thời gian làm việc từ thứ Hai đến thứ Sáu.\n"
        "Tại TP. HCM, phí duy trì tài khoản doanh nghiệp là 1.500.000đ mỗi năm.\r\n"
        "Khách hàng sử dụng mã SKU-88421 được giảm lãi suất 12.5%.\n"
        "Thời hạn giải quyết khiếu nại tối đa là 15 ngày làm việc.\n"
        "Mọi thắc mắc vui lòng liên hệ tổng đài hỗ trợ 24/7."
    )

    retriever = HybridRetriever(rrf_k=60)
    retriever.index(context)

    spans = retriever.retrieve("Phí duy trì tài khoản doanh nghiệp tại TP. HCM là 1.500.000đ.", top_k=3)
    assert len(spans) == 3
    assert "1.500.000đ" in spans[0].text
    assert spans[0].retrieval_score >= spans[1].retrieval_score >= spans[2].retrieval_score

    for sp in spans:
        assert 0.0 <= sp.retrieval_score <= 1.0
        s, e = sp.char_span
        assert context[s:e] == sp.text


def test_custom_bi_encoder_protocol_compatibility() -> None:
    class DummyBiEncoder:
        def encode(self, texts: Sequence[str]) -> list[list[float]]:
            return [[1.0, 0.0] if "12.5%" in t else [0.0, 1.0] for t in texts]

    assert isinstance(LightweightLexicalBiEncoder(), BiEncoderProtocol)
    assert isinstance(DummyBiEncoder(), BiEncoderProtocol)

    retriever = HybridRetriever(bi_encoder=DummyBiEncoder())
    context = "Câu một nói về thời gian.\nCâu hai ghi nhận lãi suất 12.5%."
    spans = retriever.retrieve_from_context(context, "Lãi suất là 12.5%", top_k=2)
    assert spans[0].sentence_index == 1
    assert "12.5%" in spans[0].text
