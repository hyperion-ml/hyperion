"""Regression cases found during the final English number-normalizer review."""

from random import Random

import pytest

from hyperion.text_norm import EnglishTextNormalizer
from hyperion.text_norm.english_number_normalizers import (
    EnglishWordToDigitsNumberNormalizer,
    EnglishDigitsToWordsNumberNormalizer,
)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("100", "one hundred"),
        ("1000", "one thousand"),
        ("100.5", "one hundred point five"),
        ("1000.5", "one thousand point five"),
        ("100100", "one hundred thousand one hundred"),
        ("1001000", "one million one thousand"),
        ("100e1000", "one hundred times ten to the power of one thousand"),
        ("¢1", "one cent"),
        ("¢ 25", "twenty five cents"),
        ("-¢25", "minus twenty five cents"),
        ("25¢", "twenty five cents"),
        ("−12", "minus twelve"),
        ("$-12", "minus twelve dollars"),
    ],
)
def test_reverse_review_fixes(text, expected):
    assert EnglishDigitsToWordsNumberNormalizer()(text) == expected
    assert EnglishTextNormalizer()(text) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("point five", "0.5"),
        ("three times ten to the 21th", "3 times 10 to the 21th"),
        ("minus 001", "-001"),
        ("minus $001", "-$001"),
        ("minus dollars", "minus dollars"),
        ("minus point hello", "minus point hello"),
        ("two and a half swiss francs", "CHF2.5"),
        ("one and a half times ten to the sixth", "1.5e6"),
        ("twenty-one dollars", "$21"),
        ("minus twenty-one dollars", "-$21"),
        ("one hundred and twenty-one swiss francs", "CHF121"),
        ("twenty-one times ten to the third", "21e3"),
        (".5", "0.5"),
        ("minus point five", "-0.5"),
        ("1.00", "1.00"),
        ("one point zero zero", "1.00"),
        ("one oh one", "101"),
        ("point oh five", "0.05"),
        ("oh hello", "oh hello"),
        ("an o ring", "an o ring"),
        ("double oh seven", "007"),
        ("one hundred pence", "£1"),
        ("minus one hundred pence", "-£1"),
        ("one hundred and five pence", "£1.05"),
        ("one dollar and one hundred cents", "$1 and ¢100"),
        ("one dollar and one hundred and fifty cents", "$1 and ¢150"),
        ("one point two pounds and fifty pence", "£1.20 and £0.50"),
        ("ten pounds and five cents", "£10 and ¢5"),
        ("one point two times ten to the fifth and six apples", "1.2e5 and 6 apples"),
        (
            "one point two times ten to the power of minus six and twelve dollars",
            "1.2e-6 and $12",
        ),
        ("three times ten to the power of one hundred and five", "3e105"),
        ("minus $12", "-$12"),
        ("$-1.25", "-$1.25"),
        ("−$1.25", "-$1.25"),
        ("−0.5", "-0.5"),
        ("$1.5", "$1.50"),
        ("$1.50", "$1.50"),
        ("one dollar and fifty cents", "$1.50"),
        ("1.5 dollars", "$1.50"),
        ("£1.0", "£1"),
        ("CAD12.5", "CAD12.50"),
        ("1,234 swiss francs", "CHF1234"),
    ],
)
def test_forward_review_fixes(text, expected):
    assert EnglishWordToDigitsNumberNormalizer()(text) == expected
    forward = EnglishTextNormalizer(
        standardize_numbers_words_to_digits=True, standardize_numbers_digits_to_words=False
    )
    assert forward(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "10-20 dollars",
        "1,2 dollars",
        "1.2.3 dollars",
        "2024-01-02 dollars",
        "12:30 pounds",
        "1e--3 dollars",
        "1e3.4 dollars",
        "--12",
        "12%%",
        "12$€",
        "$0.50€",
        "$0.50USD",
        "₿12",
        "฿12",
        "₿ 12",
        "12 ₿",
        "$001",
        "₹001.25",
        "001.25",
        "-001",
    ],
)
def test_numeric_envelopes_are_not_partially_converted(text):
    for normalize in (
        EnglishWordToDigitsNumberNormalizer(),
        EnglishDigitsToWordsNumberNormalizer(),
        EnglishTextNormalizer(),
    ):
        expected = (
            text.lower() if isinstance(normalize, EnglishTextNormalizer) else text
        )
        assert normalize(text) == expected


@pytest.mark.parametrize(
    "text", ["$1000000000000", "1000000000000%", "-1000000000000%", "£1000000000000.25"]
)
def test_out_of_range_values_retain_their_units(text):
    assert EnglishDigitsToWordsNumberNormalizer()(text) == text


def test_large_integer_and_ordinal_round_trips():
    forward, reverse = EnglishWordToDigitsNumberNormalizer(), EnglishDigitsToWordsNumberNormalizer()
    random = Random(173)
    values = [0, 1, 100, 1000, 100100, 1001000, 999_999_999_999]
    values += [random.randrange(10**12) for _ in range(200)]
    for value in values:
        suffix = (
            "th"
            if 10 <= value % 100 <= 20
            else {1: "st", 2: "nd", 3: "rd"}.get(value % 10, "th")
        )
        for source in (str(value), "-" + str(value), str(value) + suffix):
            expected = "one" if source == "1" else source
            assert forward(reverse(source)) == expected, source


def test_long_numeric_sequences_and_symbol_runs_do_not_crash():
    for text in ("9" * 5000, "$" * 500, "1e" + "-" * 500 + "3"):
        assert EnglishWordToDigitsNumberNormalizer()(text) == text
        assert EnglishDigitsToWordsNumberNormalizer()(text) == text
