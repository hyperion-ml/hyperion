"""Regression tests for explicitly identified Algerian-dinar amounts in French."""

from hyperion.text_norm.french_number_normalizer import (
    FrenchDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.french_text_normalizer import FrenchTextNormalizer


def test_french_dzd_whole_and_fractional_amounts():
    normalize = FrenchDigitsToWordsNumberNormalizer()
    examples = {
        "DZD 0": "zéro dinar algérien",
        "DZD 1": "un dinar algérien",
        "DZD 2": "deux dinars algériens",
        "3 DZD": "trois dinars algériens",
        "DZD 1,01": "un dinar algérien et un centime",
        "DZD 2,50": "deux dinars algériens et cinquante centimes",
        "DZD 0,05": "cinq centimes de dinar algérien",
        "−DZD 1,50": "moins un dinar algérien et cinquante centimes",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    assert FrenchTextNormalizer()("Prix : DZD 2,50.") == (
        "prix deux dinars algériens et cinquante centimes"
    )


def test_french_dzd_unsupported_precision_and_syntax_are_preserved():
    normalize = FrenchDigitsToWordsNumberNormalizer()
    for source in ("DZD 1,234", "DZD 1.50", "DZD 01,50", "DZD 1,5e2"):
        assert normalize(source) == source
