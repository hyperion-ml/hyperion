"""Boundary and mixed-input regressions from the second English number review."""

import pytest

from hyperion.text_norm import EnglishTextNormalizer
from hyperion.text_norm.english_number_normalizers import (
    EnglishWordToDigitsNumberNormalizer,
    EnglishDigitsToWordsNumberNormalizer,
)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("one hundred 23", "123"),
        ("one thousand 123", "1123"),
        ("2 hundred 30", "230"),
        ("two million 350 thousand", "2350000"),
        ("one hundred 23rd", "123rd"),
        ("one thousand 123rd", "1123rd"),
        ("one hundred 21th", "100 21th"),
        ("one hundred 023", "100 023"),
        ("one hundred 23 dollars", "$123"),
        ("minus one hundred 23 dollars", "-$123"),
        ("one point 05", "1.05"),
        ("zero point 05", "0.05"),
        ("one point zero 05", "1.005"),
        ("one point 05 million", "1050000"),
        ("one point 0.05", "one point 0.05"),
        ("minus point 0.05", "minus point 0.05"),
        ("ten hundred thousand", "1000000"),
        ("twelve hundred thousand", "1200000"),
        ("ten hundred thousandth", "1000000th"),
        ("one thousand hundred", "100000"),
        ("two thousand three hundred million", "2300000000"),
        ("two thousand three hundred millionth", "2300000000th"),
        ("one billion two hundred thousand", "1000200000"),
        ("$12 dollars", "$12"),
        ("minus $12 dollars", "-$12"),
        ("minus $2 million dollars", "-$2000000"),
        ("$12 euros", "$12 euros"),
        ("minus $12 euros", "-$12 euros"),
        ("$2 times ten to the third dollars", "$2e3"),
        ("CHF2 times ten to the third swiss francs", "CHF2e3"),
        ("1.5 million GBP", "£1500000"),
        ("2 million ₺", "₺2000000"),
        ("12€ million", "€12000000"),
        ("2million€", "€2000000"),
        ("$1.5million", "$1500000"),
        ("USD1.5million", "$1500000"),
        ("1.5millionGBP", "£1500000"),
        ("1.5million", "1500000"),
        ("١.٥", "1.5"),
        ("١.٥£", "£1.50"),
        ("one point ٠٥", "1.05"),
        ("١.٥e٢", "1.5e2"),
    ],
)
def test_forward_mixed_input_boundaries(text, expected):
    assert EnglishWordToDigitsNumberNormalizer()(text) == expected
    forward = EnglishTextNormalizer(
        standardize_numbers_words_to_digits=True, standardize_numbers_digits_to_words=False
    )
    assert forward(text) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("$1.5 million", "one million five hundred thousand dollars"),
        ("USD2 billion", "two billion dollars"),
        ("1.5 million GBP", "one million five hundred thousand pounds"),
        ("1.5 million pounds", "one million five hundred thousand pounds"),
        ("$2,000 million", "two billion dollars"),
        ("-$2.5 billion", "minus two billion five hundred million dollars"),
        ("$-2.5 billion", "minus two billion five hundred million dollars"),
        ("CAD2 thousand", "two thousand canadian dollars"),
        ("¢50 million", "fifty million cents"),
        ("$1.5million", "one million five hundred thousand dollars"),
        ("1.5millionGBP", "one million five hundred thousand pounds"),
        ("USD٠.٥million", "five hundred thousand dollars"),
        ("£0.0000000000001 trillion", "ten pence"),
        ("$2 million USD", "two million dollars"),
        ("1.5million", "one point five million"),
    ],
)
def test_reverse_scaled_currencies(text, expected):
    assert EnglishDigitsToWordsNumberNormalizer()(text) == expected
    assert EnglishTextNormalizer()(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "$2 trillion",
        "$2trillion",
        "$002 million",
        "$2 million euros",
        "$2 million€",
        "--$2 million",
        "₿1.5million",
        "1.5million₿",
        "12₿million",
        "+$2 million",
        "٠٠١.٥",
    ],
)
def test_reverse_unsupported_scaled_values_are_not_partially_verbalized(text):
    assert EnglishDigitsToWordsNumberNormalizer()(text) == text


def test_multiple_scaled_amounts_keep_sentence_boundaries():
    text = "Pay USD1.5million, then CAD2thousand!"
    assert EnglishDigitsToWordsNumberNormalizer()(text) == (
        "Pay one million five hundred thousand dollars, then two thousand canadian dollars!"
    )


@pytest.mark.parametrize(
    "text",
    ["--1.5million", "1,2million", "₿1.5million", "1.5million₿", "12₿million", "٠٠١.٥"],
)
def test_forward_compact_numbers_do_not_rewrite_unsupported_fragments(text):
    assert EnglishWordToDigitsNumberNormalizer()(text) == text


@pytest.mark.parametrize(
    "text, digits, words",
    [
        ("try 12", "try 12", "try twelve"),
        ("rub 12 times", "rub 12 times", "rub twelve times"),
        ("1 try left", "one try left", "one try left"),
        ("try 2million", "try 2000000", "try two million"),
        ("try 1e6", "try 1e6", "try one times ten to the power of six"),
        ("TRY 12", "₺12", "twelve turkish lira"),
        ("RUB12", "₽12", "twelve rubles"),
        ("12 RUB", "₽12", "twelve rubles"),
        ("2millionTRY", "₺2000000", "two million turkish lira"),
    ],
)
def test_ordinary_verbs_and_explicit_currency_codes(text, digits, words):
    assert EnglishWordToDigitsNumberNormalizer()(text) == digits
    assert EnglishDigitsToWordsNumberNormalizer()(text) == words
    forward = EnglishTextNormalizer(
        standardize_numbers_words_to_digits=True, standardize_numbers_digits_to_words=False
    )
    assert forward(text) == digits
    assert EnglishTextNormalizer()(text) == words


def test_currency_code_case_preservation_respects_disabled_number_conversion():
    normalize = EnglishTextNormalizer(standardize_numbers_digits_to_words=False)
    assert normalize("TRY 12") == "try 12"
    assert normalize("TRY AGAIN") == "try again"
    assert normalize("RUB1.5") == "rub1.5"
    assert normalize("TRY1.5") == "try1.5"
