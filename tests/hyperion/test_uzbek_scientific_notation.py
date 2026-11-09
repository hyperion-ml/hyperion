"""Tests for sourced Uzbek scientific-notation rendering."""

import pytest

from hyperion.text_norm.uzbek_number_normalizer import (
    UzbekDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.uzbek_text_normalizer import UzbekTextNormalizer


@pytest.mark.parametrize(
    ("script", "text", "expected"),
    [
        (
            "latin",
            "2E-23",
            "ikki koʻpaytirilgan oʻnning minus yigirma uchinchi darajasi",
        ),
        (
            "latin",
            "6,02 × 10^3",
            "olti butun yuzdan ikki koʻpaytirilgan oʻnning uchinchi darajasi",
        ),
        (
            "cyrillic",
            "2E-23",
            "икки кўпайтирилган ўннинг минус йигирма учинчи даражаси",
        ),
        (
            "latin",
            "1,05e10",
            "bir butun yuzdan besh koʻpaytirilgan oʻnning oʻninchi darajasi",
        ),
        (
            "latin",
            "1,000e3",
            "bir butun mingdan nol koʻpaytirilgan oʻnning uchinchi darajasi",
        ),
    ],
)
def test_uzbek_scientific_notation(script: str, text: str, expected: str) -> None:
    normalizer = UzbekDigitsToWordsNumberNormalizer(script=script)
    assert normalizer(text) == expected


def test_uzbek_scientific_notation_preserves_explicit_positive_exponent_sign() -> None:
    assert UzbekDigitsToWordsNumberNormalizer()("1e+3") == (
        "bir koʻpaytirilgan oʻnning musbat uchinchi darajasi"
    )


@pytest.mark.parametrize(
    "text",
    [
        "0,5e3",  # Scientific mantissa is not in normalized [1, 10) form.
        "12e3",
        "1,000000e3",  # More than five fractional places is unsupported.
        "1e100",  # Ordinal exponent wording is validated only through 99.
        "1e",
        "1e3.2",
    ],
)
def test_unsupported_uzbek_scientific_notation_is_preserved(text: str) -> None:
    assert UzbekDigitsToWordsNumberNormalizer()(text) == text


def test_uzbek_scientific_notation_survives_text_normalizer_pipeline() -> None:
    normalizer = UzbekTextNormalizer(remove_punctuation=False)
    assert normalizer("2E-23") == (
        "ikki koʻpaytirilgan oʻnning minus yigirma uchinchi darajasi"
    )
