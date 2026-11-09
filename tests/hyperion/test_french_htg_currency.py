"""Regression tests for explicitly identified Haitian-gourde amounts in French."""

from hyperion.text_norm.french_number_normalizer import (
    FrenchDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.french_text_normalizer import FrenchTextNormalizer


def test_french_htg_whole_and_fractional_amounts():
    normalize = FrenchDigitsToWordsNumberNormalizer()
    examples = {
        "HTG 0": "zéro gourde haïtienne",
        "HTG 1": "une gourde haïtienne",
        "HTG 2": "deux gourdes haïtiennes",
        "3 HTG": "trois gourdes haïtiennes",
        "HTG 1,01": "une gourde haïtienne et un centime",
        "HTG 2,50": "deux gourdes haïtiennes et cinquante centimes",
        "HTG 0,05": "cinq centimes de gourde haïtienne",
        "−HTG 1,50": "moins une gourde haïtienne et cinquante centimes",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    assert FrenchTextNormalizer()("Prix : HTG 2,50.") == (
        "prix deux gourdes haïtiennes et cinquante centimes"
    )


def test_french_htg_unsupported_precision_and_syntax_are_preserved():
    normalize = FrenchDigitsToWordsNumberNormalizer()
    for source in ("HTG 1,234", "HTG 1.50", "HTG 01,50", "HTG 1,5e2"):
        assert normalize(source) == source
