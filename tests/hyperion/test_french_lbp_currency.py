"""Tests for explicitly identified Lebanese-pound amounts in French."""

from hyperion.text_norm.french_number_normalizer import (
    FrenchDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.french_text_normalizer import FrenchTextNormalizer


def test_french_explicit_lbp_whole_unit_amounts():
    normalize = FrenchDigitsToWordsNumberNormalizer()
    examples = {
        "LBP 0": "zéro livre libanaise",
        "LBP 1": "un livre libanaise",
        "2 LBP": "deux livres libanaises",
        "−LBP 1 250": "moins mille deux cent cinquante livres libanaises",
        "LBP 1 000 000": "un million de livres libanaises",
        "1000000 LBP": "un million de livres libanaises",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    assert FrenchTextNormalizer()("Montant : 2 LBP.") == (
        "montant deux livres libanaises"
    )


def test_french_lbp_requires_explicit_code_and_preserves_unsupported_forms():
    normalize = FrenchDigitsToWordsNumberNormalizer()
    for source in (
        "LBP 1,50",
        "LBP 01",
        "LBP 1,234",
        "LBP 1 23",
    ):
        assert normalize(source) == source
