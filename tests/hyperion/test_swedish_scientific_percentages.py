"""Regression tests for Swedish scientific percentage normalization."""

from hyperion.text_norm.swedish_number_normalizer import (
    SwedishDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.swedish_text_normalizer import SwedishTextNormalizer


def test_swedish_scientific_percentages_append_procent():
    normalize = SwedishDigitsToWordsNumberNormalizer()
    text_normalize = SwedishTextNormalizer()
    examples = {
        "1e3%": "ett gånger tio upphöjt till tre procent",
        "-2,5e+3%": ("minus två komma fem gånger tio upphöjt till plus tre procent"),
        "+3×10^-2％": ("plus tre gånger tio upphöjt till minus två procent"),
    }
    for source, expected in examples.items():
        assert normalize(source) == expected
        assert text_normalize(source) == expected


def test_swedish_preserves_currency_attached_and_invalid_scientific_percents():
    normalize = SwedishDigitsToWordsNumberNormalizer()
    for source in (
        "SEK 5e3%",
        "5e3% EUR",
        "kr. 5e3%",
        "5e3% kronor",
        "1e+%",
        "01e3%",
        "1e3%%",
    ):
        assert normalize(source) == source
