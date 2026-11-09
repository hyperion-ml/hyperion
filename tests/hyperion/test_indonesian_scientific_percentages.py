"""Regression tests for Indonesian scientific percentages."""

from hyperion.text_norm.indonesian_number_normalizer import (
    IndonesianDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.indonesian_text_normalizer import IndonesianTextNormalizer


def test_indonesian_scientific_percentages_preserve_exponents_and_signs():
    normalize = IndonesianDigitsToWordsNumberNormalizer()
    text_normalize = IndonesianTextNormalizer()
    examples = {
        "1e3%": "satu kali sepuluh pangkat tiga persen",
        "-2,5e+3%": "negatif dua koma lima kali sepuluh pangkat positif tiga persen",
        "+3,2×10^-3%": (
            "positif tiga koma dua kali sepuluh pangkat negatif tiga persen"
        ),
        "2×10⁻³％": "dua kali sepuluh pangkat negatif tiga persen",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source
        assert text_normalize(source) == expected, source


def test_indonesian_scientific_percentages_preserve_ambiguous_forms():
    normalize = IndonesianDigitsToWordsNumberNormalizer()
    for source in (
        "1e+%",
        "01e3%",
        "USD 1e3%",
        "1e3% USD",
    ):
        assert normalize(source) == source

    text_normalize = IndonesianTextNormalizer()
    assert text_normalize("USD 1e3% and 1e3% USD") == "usd 1e3% and 1e3% usd"
