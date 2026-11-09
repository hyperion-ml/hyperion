"""Tests for explicitly identified Vanuatu-vatu amounts in French."""

from hyperion.text_norm.french_number_normalizer import (
    FrenchDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.french_text_normalizer import FrenchTextNormalizer


def test_french_explicit_vuv_whole_unit_amounts():
    normalize = FrenchDigitsToWordsNumberNormalizer()
    examples = {
        "VUV 0": "zéro vatu",
        "VUV 1": "un vatu",
        "VUV 2": "deux vatus",
        "3 VUV": "trois vatus",
        "−VUV 1 250": "moins mille deux cent cinquante vatus",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    assert FrenchTextNormalizer()("Prix : 2 VUV.") == "prix deux vatus"


def test_french_vuv_has_no_fractional_amount_support():
    normalize = FrenchDigitsToWordsNumberNormalizer()
    for source in ("VUV 1,50", "VUV 1.50", "1,50 VUV", "VUV 01"):
        assert normalize(source) == source
