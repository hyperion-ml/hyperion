"""Regression tests for explicit Swiss-franc expansion in Spanish."""

from hyperion.text_norm.spanish_number_normalizer import (
    SpanishDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.spanish_text_normalizer import SpanishTextNormalizer


def test_spanish_chf_major_and_minor_units():
    normalize = SpanishDigitsToWordsNumberNormalizer()
    examples = {
        "CHF 0": "cero francos suizos",
        "CHF 1": "un franco suizo",
        "2 CHF": "dos francos suizos",
        "CHF 1,01": "un franco suizo con un céntimo",
        "CHF 2,50": "dos francos suizos con cincuenta céntimos",
        "CHF 0,50": "cincuenta céntimos de franco suizo",
        "−CHF 0,05": "menos cinco céntimos de franco suizo",
        "CHF 1.50": "un franco suizo con cincuenta céntimos",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    assert SpanishTextNormalizer()("Cuesta CHF 1,50.") == (
        "cuesta un franco suizo con cincuenta céntimos"
    )


def test_spanish_chf_preserves_ambiguous_and_unsupported_amounts():
    normalize = SpanishDigitsToWordsNumberNormalizer()
    for source in ("CHF 1,234", "CHF 1,2345", "Fr. 12.50", "$12.50"):
        assert normalize(source) == source
