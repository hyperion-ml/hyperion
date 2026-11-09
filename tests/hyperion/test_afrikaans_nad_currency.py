"""Regression coverage for explicit Namibian dollar amounts in Afrikaans."""

import pytest

from hyperion.text_norm.afrikaans_number_normalizer import (
    AfrikaansDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.afrikaans_text_normalizer import AfrikaansTextNormalizer


@pytest.mark.parametrize(
    "source, expected",
    [
        ("N$1", "een Namibiese dollar"),
        ("NAD 1", "een Namibiese dollar"),
        ("2,50 NAD", "twee Namibiese dollar en vyftig sent"),
        ("N$0,05", "nul Namibiese dollar en vyf sent"),
        ("1.000,00 NAD", "eenduisend Namibiese dollar"),
        ("R1", "een rand"),
    ],
)
def test_afrikaans_explicit_currency_rendering(source, expected):
    assert AfrikaansDigitsToWordsNumberNormalizer()(source) == expected


@pytest.mark.parametrize("source", ["$1", "N$1,005", "N$01,50", "N$1e3"])
def test_afrikaans_preserves_ambiguous_or_unsupported_currency_forms(source):
    assert AfrikaansDigitsToWordsNumberNormalizer()(source) == source


def test_afrikaans_text_pipeline_expands_nad_before_symbol_cleanup():
    assert AfrikaansTextNormalizer()("Koste N$1,00.") == "koste een Namibiese dollar"
    assert AfrikaansTextNormalizer()("Koste: +NAD 1,50.") == (
        "koste positief een Namibiese dollar en vyftig sent"
    )
