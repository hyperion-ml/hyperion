"""Tests for Hungarian currency amounts associated with Hungarian locales."""

from hyperion.text_norm.hungarian_number_normalizer import (
    HungarianDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.hungarian_text_normalizer import HungarianTextNormalizer


def test_hungarian_explicit_regional_currencies() -> None:
    """Render explicit euro, Romanian leu, Serbian dinar, and hryvnia amounts."""
    normalize = HungarianDigitsToWordsNumberNormalizer()
    cases = {
        "EUR 1": "egy euró",
        "2 EUR": "két euró",
        "EUR 1,50": "egy euró ötven cent",
        "€0,01": "nulla euró egy cent",
        "−€2,05": "mínusz két euró öt cent",
        "RON 1": "egy román lej",
        "2 RON": "két román lej",
        "RSD 3": "három szerb dinár",
        "UAH 4": "négy ukrán hryvna",
        "₴5": "öt ukrán hryvna",
        "CZK 6": "hat cseh korona",
        "Kč 7": "hét cseh korona",
        "PLN 8": "nyolc lengyel zloty",
        "9 zł": "kilenc lengyel zloty",
        "MDL 10": "tíz moldovai lej",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source

    normalize_text = HungarianTextNormalizer()
    assert normalize_text("EUR 1,50") == cases["EUR 1,50"]
    assert normalize_text("RON 1") == cases["RON 1"]


def test_hungarian_regional_currencies_preserve_unsupported_forms() -> None:
    """Preserve unvalidated minor units, precision, and ambiguous currencies."""
    normalize = HungarianDigitsToWordsNumberNormalizer()
    for source in (
        "RON 1,50",
        "RSD 2,00",
        "UAH 3,25",
        "CZK 4,00",
        "PLN 5,50",
        "MDL 6,75",
        "EUR 01",
        "EUR 1,234",
        "$12",
    ):
        assert normalize(source) == source, source
