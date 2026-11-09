"""Regression tests for explicitly identified Seychelles-rupee amounts in French."""

from hyperion.text_norm.french_number_normalizer import (
    FrenchDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.french_text_normalizer import FrenchTextNormalizer


def test_french_scr_whole_and_fractional_amounts():
    normalize = FrenchDigitsToWordsNumberNormalizer()
    examples = {
        "SCR 0": "zéro roupie des Seychelles",
        "SCR 1": "une roupie des Seychelles",
        "SCR 2": "deux roupies des Seychelles",
        "3 SCR": "trois roupies des Seychelles",
        "SCR 1,01": "une roupie des Seychelles et un cent",
        "SCR 2,50": "deux roupies des Seychelles et cinquante cents",
        "SCR 0,05": "cinq cents de roupie des Seychelles",
        "−SCR 1,50": "moins une roupie des Seychelles et cinquante cents",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    assert FrenchTextNormalizer()("Prix : SCR 2,50.") == (
        "prix deux roupies des seychelles et cinquante cents"
    )


def test_french_scr_unsupported_precision_and_syntax_are_preserved():
    normalize = FrenchDigitsToWordsNumberNormalizer()
    for source in ("SCR 1,234", "SCR 1.50", "SCR 01,50", "SCR 1,5e2"):
        assert normalize(source) == source
