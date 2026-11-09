"""Regression tests for explicitly identified Tunisian-dinar amounts in French."""

from hyperion.text_norm.french_number_normalizer import (
    FrenchDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.french_text_normalizer import FrenchTextNormalizer


def test_french_tnd_whole_and_millime_amounts():
    normalize = FrenchDigitsToWordsNumberNormalizer()
    examples = {
        "TND 0": "zéro dinar tunisien",
        "TND 1": "un dinar tunisien",
        "TND 2": "deux dinars tunisiens",
        "3 TND": "trois dinars tunisiens",
        "TND 1,001": "un dinar tunisien et un millime",
        "TND 2,050": "deux dinars tunisiens et cinquante millimes",
        "TND 0,005": "cinq millimes de dinar tunisien",
        "−TND 1,500": "moins un dinar tunisien et cinq cents millimes",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    assert FrenchTextNormalizer()("Prix : TND 2,050.") == (
        "prix deux dinars tunisiens et cinquante millimes"
    )


def test_french_tnd_unsupported_precision_and_syntax_are_preserved():
    normalize = FrenchDigitsToWordsNumberNormalizer()
    for source in ("TND 1,2345", "TND 1.500", "TND 01,500", "TND 1,5e2"):
        assert normalize(source) == source
