"""Tests for explicitly marked Romanian EUR amounts."""

from hyperion.text_norm.romanian_number_normalizer import (
    RomanianDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.romanian_text_normalizer import RomanianTextNormalizer


def test_romanian_explicit_eur_amounts():
    normalize = RomanianDigitsToWordsNumberNormalizer()
    examples = {
        "EUR 1": "un euro",
        "2 EUR": "doi euro",
        "€1,01": "un euro și un cent",
        "EUR 0,05": "zero euro și cinci cenți",
        "EUR 20,20": "douăzeci de euro și douăzeci de cenți",
        "EUR 1.234,50": "o mie două sute treizeci și patru de euro și cincizeci de cenți",
        "-EUR 1,50": "minus un euro și cincizeci de cenți",
        "+€2": "plus doi euro",
        "EUR 1,234": "EUR 1,234",
        "EUR 1,000,000": "EUR 1,000,000",
    }

    for source, expected in examples.items():
        assert normalize(source) == expected, source


def test_romanian_text_pipeline_expands_explicit_eur():
    assert RomanianTextNormalizer()("Preț: EUR 1,01.") == ("preț un euro și un cent")
