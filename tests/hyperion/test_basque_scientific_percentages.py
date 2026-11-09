"""Regression tests for Basque scientific percentage normalization."""

from hyperion.text_norm.basque_number_normalizer import (
    BasqueDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.basque_text_normalizer import BasqueTextNormalizer


def test_basque_scientific_percentages_use_the_prefix_construction():
    normalize = BasqueDigitsToWordsNumberNormalizer()
    text_normalize = BasqueTextNormalizer()
    examples = {
        "1e3%": "ehuneko bat bider hamar ber hiru",
        "-2,5e+3%": ("minus ehuneko bi koma bost bider hamar ber plus hiru"),
        "+3×10^-2％": "plus ehuneko hiru bider hamar ber minus bi",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source
        assert text_normalize(source) == expected, source


def test_basque_scientific_percentages_preserve_currency_and_invalid_forms():
    normalize = BasqueDigitsToWordsNumberNormalizer()
    for source in (
        "EUR 5e3%",
        "5e3% EUR",
        "USD 5e3%",
        "1e+%",
        "01e3%",
    ):
        assert normalize(source) == source

    text_normalize = BasqueTextNormalizer()
    assert text_normalize("EUR 5e3% and 5e3% USD") == "eur 5e3% and 5e3% usd"
