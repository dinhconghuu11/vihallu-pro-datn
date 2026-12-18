"""Tests for 5-step text normalization and deterministic `context_hash`."""
from __future__ import annotations

import unicodedata

from engine.src.text_norm import compute_context_hash, normalize_for_hash


def test_five_step_normalization_consistency() -> None:
    # Step 1: NFKC (full-width digits/letters & decomposed vs precomposed Vietnamese diacritics)
    text_a = "  Theo Điều 2.1,\tTP. HCM   áp dụng mức phí 1.500.000đ.\n\n  "
    nfd_text = unicodedata.normalize("NFD", "THEO ĐIỀU 2.1, TP. HCM áp dụng mức phí １.５００.０００đ.")

    norm_a = normalize_for_hash(text_a)
    norm_b = normalize_for_hash(nfd_text)

    assert norm_a == norm_b
    assert norm_a == "theo điều 2.1, tp. hcm áp dụng mức phí 1.500.000đ."

    hash_a = compute_context_hash(text_a)
    hash_b = compute_context_hash(nfd_text)
    assert hash_a == hash_b
    assert len(hash_a) == 64
    assert all(ch in "0123456789abcdef" for ch in hash_a)


def test_different_contexts_produce_different_hashes() -> None:
    h1 = compute_context_hash("Lãi suất ưu đãi là 12.5%/năm.")
    h2 = compute_context_hash("Lãi suất ưu đãi là 13.5%/năm.")
    assert h1 != h2
