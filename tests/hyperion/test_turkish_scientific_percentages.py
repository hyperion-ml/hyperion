"""Regression tests for Turkish scientific percentage normalization."""

from hyperion.text_norm.turkish_number_normalizer import (
    TurkishDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.turkish_text_normalizer import TurkishTextNormalizer


def test_turkish_scientific_percentages_keep_the_exponent():
    normalize = TurkishDigitsToWordsNumberNormalizer()
    text_normalize = TurkishTextNormalizer()
    examples = {
        "1e3%": "yüzde bir çarpı on üzeri üç",
        "-2,5e+3%": ("eksi yüzde iki virgül beş çarpı on üzeri artı üç"),
        "+3×10^-2％": "artı yüzde üç çarpı on üzeri eksi iki",
        "%1e3": "yüzde bir çarpı on üzeri üç",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source
        assert text_normalize(source) == expected, source


def test_turkish_scientific_percentages_preserve_currency_and_invalid_forms():
    normalize = TurkishDigitsToWordsNumberNormalizer()
    for source in (
        "EUR 5e3%",
        "5e3% USD",
        "1e+%",
        "01e3%",
    ):
        assert normalize(source) == source

    assert TurkishTextNormalizer()("EUR 5e3% and 5e3% USD") == ("eur 5e3% and 5e3% usd")
