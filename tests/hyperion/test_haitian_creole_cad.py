"""Tests for explicitly identified Canadian-dollar amounts in Haitian Creole."""

import pytest

from hyperion.text_norm.haitian_creole_number_normalizer import (
    HaitianCreoleDigitsToWordsNumberNormalizer,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("CAD 1", "yon dola kanadyen"),
        ("CAD 2.00", "de dola kanadyen"),
        ("CAD 1.50", "yon dola kanadyen ak senkant santim"),
        ("0.25 CAD", "zewo dola kanadyen ak vennsenk santim"),
        ("-CAD 2.05", "mwens de dola kanadyen ak senk santim"),
        ("CAD 0.00", "zewo dola kanadyen"),
        ("+CAD 1.50", "plis yon dola kanadyen ak senkant santim"),
        ("EUR 1.50", "yon ero ak senkant santim"),
        ("€2.05", "de ero ak senk santim"),
        ("-2.50 EUR", "mwens de ero ak senkant santim"),
    ],
)
def test_haitian_creole_explicit_cad_amounts(text: str, expected: str) -> None:
    assert HaitianCreoleDigitsToWordsNumberNormalizer()(text) == expected


@pytest.mark.parametrize(
    "text",
    ["$1.50", "CAD 1.5", "CAD 1.500", "CAD 01.50", "EUR 1.500"],
)
def test_unsupported_or_ambiguous_cad_amounts_are_preserved(text: str) -> None:
    assert HaitianCreoleDigitsToWordsNumberNormalizer()(text) == text


@pytest.mark.parametrize(
    ("text", "expected"),
    [("25", "vennsenk"), ("32", "trannde"), ("65", "swasannsenk")],
)
def test_irregular_haitian_creole_fused_tens(text: str, expected: str) -> None:
    assert HaitianCreoleDigitsToWordsNumberNormalizer()(text) == expected
