"""Regression tests for Punjabi INR and PKR digit-to-word rendering."""

import pytest

from hyperion.text_norm.punjabi_number_normalizer import (
    PunjabiDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.punjabi_text_normalizer import PunjabiTextNormalizer


@pytest.mark.parametrize(
    "script, token, expected",
    [
        (
            "gurmukhi",
            "INR 1.50",
            "ਇੱਕ ਭਾਰਤੀ ਰੁਪਿਆ ਪੰਜਾਹ ਪੈਸੇ",
        ),
        (
            "gurmukhi",
            "PKR 0.01",
            "ਸਿਫਰ ਪਾਕਿਸਤਾਨੀ ਰੁਪਏ ਇੱਕ ਪੈਸਾ",
        ),
        (
            "shahmukhi",
            "PKR 12.5",
            "باراں پاکستانی روپے پنجاہ پیسے",
        ),
        (
            "shahmukhi",
            "−₹2.25",
            "مائنس دو بھارتی روپے پچّی پیسے",
        ),
    ],
)
def test_punjabi_currency_amounts_render_in_configured_script(
    script: str, token: str, expected: str
) -> None:
    normalizer = PunjabiDigitsToWordsNumberNormalizer(script=script)

    assert normalizer(token) == expected


@pytest.mark.parametrize(
    "dialect, expected",
    [
        ("pa-IN", "ਇੱਕ ਭਾਰਤੀ ਰੁਪਿਆ"),
        ("pa-PK", "ਇੱਕ ਪਾਕਿਸਤਾਨੀ ਰੁਪਿਆ"),
    ],
)
def test_punjabi_ambiguous_rupee_symbol_uses_explicit_locale(
    dialect: str, expected: str
) -> None:
    normalizer = PunjabiDigitsToWordsNumberNormalizer(dialect=dialect)

    assert normalizer("₨ 1") == expected


def test_punjabi_ambiguous_or_unsupported_currency_amounts_are_preserved() -> None:
    normalizer = PunjabiDigitsToWordsNumberNormalizer()

    assert normalizer("₨ 1") == "₨ 1"
    assert normalizer("Rs 1") == "Rs 1"
    assert normalizer("Rs. 1") == "Rs. 1"
    assert normalizer("PKR 1.234") == "PKR 1.234"
    assert normalizer("PKR 01") == "PKR 01"


def test_punjabi_text_normalizer_keeps_currency_amounts_intact() -> None:
    normalizer = PunjabiTextNormalizer()

    assert normalizer("INR 1.50") == "ਇੱਕ ਭਾਰਤੀ ਰੁਪਿਆ ਪੰਜਾਹ ਪੈਸੇ"
    assert normalizer("PKR 0.01") == "ਸਿਫਰ ਪਾਕਿਸਤਾਨੀ ਰੁਪਏ ਇੱਕ ਪੈਸਾ"
    assert normalizer("Rs 1") == "rs 1"


def test_punjabi_gurmukhi_expands_explicit_positive_signs() -> None:
    normalize = PunjabiDigitsToWordsNumberNormalizer()

    assert normalize("+5; +2.05; +50%") == (
        "ਪਲੱਸ ਪੰਜ; ਪਲੱਸ ਦੋ ਦਸ਼ਮਲਵ ਸਿਫਰ ਪੰਜ; ਪਲੱਸ ਪੰਜਾਹ ਪ੍ਰਤੀਸ਼ਤ"
    )
    assert normalize("+INR 1.50") == "ਪਲੱਸ ਇੱਕ ਭਾਰਤੀ ਰੁਪਿਆ ਪੰਜਾਹ ਪੈਸੇ"
    assert normalize("+₹2") == "ਪਲੱਸ ਦੋ ਭਾਰਤੀ ਰੁਪਏ"
    assert normalize("+5 + 2") == "+5 + 2"
    assert PunjabiTextNormalizer()("+5; +2.05; +50%") == (
        "ਪਲੱਸ ਪੰਜ ਪਲੱਸ ਦੋ ਦਸ਼ਮਲਵ ਸਿਫਰ ਪੰਜ ਪਲੱਸ ਪੰਜਾਹ ਪ੍ਰਤੀਸ਼ਤ"
    )


def test_punjabi_shahmukhi_preserves_unvalidated_positive_sign_reading() -> None:
    normalize = PunjabiDigitsToWordsNumberNormalizer(script="shahmukhi")

    assert normalize("+5; +2.05; +50%; +PKR 1.50") == ("+5; +2.05; +50%; +PKR 1.50")
