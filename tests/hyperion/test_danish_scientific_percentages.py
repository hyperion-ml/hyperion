"""Regression tests for Danish scientific percentage normalization."""

from hyperion.text_norm.danish_number_normalizer import (
    DanishDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.danish_text_normalizer import DanishTextNormalizer


def test_danish_scientific_percentages_append_procent():
    normalize = DanishDigitsToWordsNumberNormalizer()
    text_normalize = DanishTextNormalizer()
    examples = {
        "1e3%": "en gange ti opløftet til eksponenten tre procent",
        "-2,5e+3%": (
            "minus to komma fem gange ti opløftet til eksponenten plus tre procent"
        ),
        "+3×10^-2％": ("plus tre gange ti opløftet til eksponenten minus to procent"),
    }
    for source, expected in examples.items():
        assert normalize(source) == expected
        assert text_normalize(source) == expected


def test_danish_preserves_currency_attached_and_invalid_scientific_percents():
    normalize = DanishDigitsToWordsNumberNormalizer()
    for source in (
        "DKK 5e3%",
        "5e3% EUR",
        "kr. 5e3%",
        "5e3% kr",
        "1e+%",
        "01e3%",
        "1e3%%",
    ):
        assert normalize(source) == source
