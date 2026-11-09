"""Tests for signed Javanese rupiah amount normalization."""

from hyperion.text_norm.javanese_number_normalizer import (
    JavaneseDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.javanese_text_normalizer import JavaneseTextNormalizer


def test_javanese_expands_negative_explicit_idr_amounts() -> None:
    normalize = JavaneseDigitsToWordsNumberNormalizer()
    assert normalize("−Rp1.000,50") == "minus sèwu rupiah sèket sen"
    assert normalize("Rp−1,50") == "minus siji rupiah sèket sen"
    assert normalize("−1,50 IDR") == "minus siji rupiah sèket sen"


def test_javanese_expands_positive_signs_and_preserves_unknown_currency() -> None:
    normalize = JavaneseDigitsToWordsNumberNormalizer()
    assert normalize("+Rp1,50") == "positif siji rupiah sèket sen"
    assert normalize("USD 1.50") == "USD 1.50"


def test_javanese_expands_positive_cardinal_decimal_percent_and_scientific() -> None:
    normalize = JavaneseDigitsToWordsNumberNormalizer()
    assert normalize("+5") == "positif lima"
    assert normalize("+2,50") == "positif loro koma lima das"
    assert normalize("+25%") == "positif selawé persen"
    assert normalize("+2,5e+4") == (
        "positif loro koma lima ping sepuluh pangkat positif papat"
    )


def test_javanese_keeps_signed_arithmetic_expressions_intact() -> None:
    normalize = JavaneseDigitsToWordsNumberNormalizer()
    assert normalize("+5 + 2") == "+5 + 2"
    assert normalize("2+3") == "2+3"


def test_javanese_expands_supported_negative_cardinal_integers() -> None:
    normalize = JavaneseDigitsToWordsNumberNormalizer()
    assert normalize("-12") == "minus rolas"
    assert normalize("−1") == "minus siji"
    assert normalize("-999999999") == (
        "minus sangang atus sangang puluh sanga yuta sangang atus sangang "
        "puluh sanga èwu sangang atus sangang puluh sanga"
    )


def test_javanese_preserves_unsupported_signed_cardinal_forms() -> None:
    normalize = JavaneseDigitsToWordsNumberNormalizer()
    assert normalize("-01") == "-01"
    assert normalize("-1000000000") == "minus samilyar"
    assert normalize("-1000000000000") == "-1000000000000"
    assert normalize("5-1") == "5-1"


def test_javanese_text_normalizer_expands_negative_idr_amounts() -> None:
    normalize = JavaneseTextNormalizer()
    assert normalize("Regane −Rp1.000,50.") == "regane minus sèwu rupiah sèket sen"
    assert normalize("Asile -12.") == "asile minus rolas"


def test_javanese_text_normalizer_expands_positive_numeric_expressions() -> None:
    normalize = JavaneseTextNormalizer()
    assert normalize("+5 lan +2,5%") == "positif lima lan positif loro koma lima persen"
