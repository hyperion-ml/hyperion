"""Scaled explicit TMT amount normalization."""

from hyperion.text_norm.turkmen_number_normalizer import (
    TurkmenDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.turkmen_text_normalizer import TurkmenTextNormalizer


def test_turkmen_explicit_tmt_scaled_amounts():
    normalize = TurkmenDigitsToWordsNumberNormalizer()
    assert normalize("TMT 2 million") == "iki million manat"
    assert normalize("TMT 10 million") == "on million manat"
    assert normalize("2 million TMT") == "iki million manat"
    assert normalize("−TMT 3 milliard") == "otrisatel üç milliard manat"
    assert normalize("TMT 2,5 million") == "TMT 2,5 million"
    assert normalize("TMT 1000 milliard") == "TMT 1000 milliard"
    assert normalize("TMT 02 million") == "TMT 02 million"
    assert normalize("2 million") == "iki million"


def test_turkmen_scaled_tmt_amounts_survive_text_pipeline():
    assert TurkmenTextNormalizer()("TMT 2 million.") == "iki million manat"
