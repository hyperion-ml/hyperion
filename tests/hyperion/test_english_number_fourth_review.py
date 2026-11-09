"""Regressions for malformed separators, additive zero, and currency identity."""

import pytest

from hyperion.text_norm import EnglishTextNormalizer
from hyperion.text_norm.english_number_normalizers import (
    EnglishWordToDigitsNumberNormalizer,
    EnglishDigitsToWordsNumberNormalizer,
)


@pytest.mark.parametrize(
    "text",
    [
        "12..5",
        "1,,000",
        "12::30",
        "12--5",
        "1...2",
        "1.2..3",
        "1e3..4",
        "$1e3..4",
        "1e3,,4",
        "1e3::4",
        "1e3--4",
        "1..2e3",
    ],
)
def test_malformed_separators_remain_atomic(text):
    assert EnglishWordToDigitsNumberNormalizer()(text) == text
    assert EnglishDigitsToWordsNumberNormalizer()(text) == text
    assert EnglishWordToDigitsNumberNormalizer()(f"pay {text}, then two") == f"pay {text}, then 2"
    assert EnglishDigitsToWordsNumberNormalizer()(f"pay {text}, then 2") == (
        f"pay {text}, then two"
    )


@pytest.mark.parametrize(
    "text, expected",
    [
        ("one hundred and zero", "100"),
        ("two thousand and zero", "2000"),
        ("one million and zero", "1000000"),
        ("minus one hundred and zero", "-100"),
        ("one hundred and zero dollars", "$100"),
        ("one hundred and zero percent", "100%"),
        ("one hundred and zero point five", "100.5"),
        ("one zero zero", "100"),
        ("one point zero zero", "1.00"),
    ],
)
def test_additive_zero_does_not_append_a_digit(text, expected):
    assert EnglishWordToDigitsNumberNormalizer()(text) == expected


@pytest.mark.parametrize(
    "symbol, unit",
    [
        ("€", "euros"),
        ("CAD", "canadian dollars"),
        ("AUD", "australian dollars"),
        ("NZD", "new zealand dollars"),
        ("SGD", "singapore dollars"),
        ("HKD", "hong kong dollars"),
    ],
)
@pytest.mark.parametrize("fraction, words", [("01", "one cent"), ("10", "ten cents")])
@pytest.mark.parametrize("sign", ["", "-"])
def test_subunit_amounts_keep_their_currency(symbol, unit, fraction, words, sign):
    text = f"{sign}{symbol}0.{fraction}"
    expected = ("minus " if sign else "") + f"zero {unit} and {words}"
    reverse = EnglishDigitsToWordsNumberNormalizer()(text)
    assert reverse == expected
    assert EnglishTextNormalizer()(text) == expected
    assert EnglishWordToDigitsNumberNormalizer()(reverse) == text


@pytest.mark.parametrize(
    "text, expected", [("$0.10", "ten cents"), ("£0.10", "ten pence")]
)
def test_existing_dollar_and_pound_minor_unit_conventions(text, expected):
    assert EnglishDigitsToWordsNumberNormalizer()(text) == expected
