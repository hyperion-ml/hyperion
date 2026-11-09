"""Regression tests for explicit rupiah amounts in Javanese."""

import pytest

from hyperion.text_norm.javanese_number_normalizer import (
    JavaneseDigitsToWordsNumberNormalizer,
)


@pytest.mark.parametrize(
    "register, text, expected",
    [
        ("ngoko", "Rp 1.000", "sèwu rupiah"),
        ("ngoko", "IDR 25", "selawé rupiah"),
        ("krama", "1.000 IDR", "setunggal èwu rupiah"),
        ("krama", "Rp 25", "selangkung rupiah"),
    ],
)
def test_javanese_explicit_idr_whole_amounts(register, text, expected):
    normalizer = JavaneseDigitsToWordsNumberNormalizer(register=register)
    assert normalizer(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "Rp 01.000",
        "USD 1.000",
        "Rp 1.000.000.000.000",
    ],
)
def test_javanese_preserves_unsupported_or_ambiguous_currency_amounts(text):
    normalizer = JavaneseDigitsToWordsNumberNormalizer()
    assert normalizer(text) == text


def test_javanese_idr_amount_keeps_surrounding_text():
    normalizer = JavaneseDigitsToWordsNumberNormalizer()
    assert normalizer("Regane Rp 1.000.") == "Regane sèwu rupiah."


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Rp 1.000,50", "sèwu rupiah sèket sen"),
        ("Rp -1.000", "minus sèwu rupiah"),
    ],
)
def test_javanese_expands_supported_fractional_and_negative_idr(text, expected):
    normalizer = JavaneseDigitsToWordsNumberNormalizer()
    assert normalizer(text) == expected
