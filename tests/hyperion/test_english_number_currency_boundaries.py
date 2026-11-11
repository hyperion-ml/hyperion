"""Currency composition must consume complete supported numeric expressions."""

import pytest

from hyperion.text_norm import EnglishTextNormalizer
from hyperion.text_norm.english_number_normalizers import (
    EnglishWordToDigitsNumberNormalizer,
    EnglishDigitsToWordsNumberNormalizer,
)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("one dollar and .5 cents", "$1 and ¢0.5"),
        ("one dollar and zero point five cents", "$1 and ¢0.5"),
        ("$1 and ¢5.5", "$1 and ¢5.5"),
        ("$1 and ¢5-6", "$1 and ¢5-6"),
        ("$1 and ¢5st", "$1 and ¢5st"),
        ("$1 and ¢5e2", "$1 and ¢5e2"),
        ("$1.001 and five cents", "$1.001 and ¢5"),
        ("005 pence", "005 pence"),
        ("٠٠٥ pence", "٠٠٥ pence"),
        ("minus 005 pence", "-005 pence"),
        ("one dollar and 005 cents", "$1 and 005 cents"),
        ("one dollar and ٠٠٥ cents", "$1 and ٠٠٥ cents"),
        ("one dollar and 05 cents", "$1 and 05 cents"),
        ("$1 and ¢005", "$1 and ¢005"),
        ("$001 and ¢5", "$001 and ¢5"),
    ],
)
def test_unsupported_minor_units_are_not_partially_combined(text, expected):
    assert EnglishWordToDigitsNumberNormalizer()(text) == expected
    normalize = EnglishTextNormalizer(
        standardize_numbers_words_to_digits=True, standardize_numbers_digits_to_words=False
    )
    assert normalize(text) == expected


@pytest.mark.parametrize("symbol", ["$", "€", "CAD", "AUD", "NZD", "SGD", "HKD"])
@pytest.mark.parametrize(
    "major, minor, expected",
    [
        ("1", "100", "1 and ¢100"),
        ("1", "105", "1 and ¢105"),
        ("1.50", "5", "1.50 and ¢5"),
        ("1", "5", "1.05"),
    ],
)
@pytest.mark.parametrize("sign", ["", "-"])
def test_symbol_amounts_format_minor_units_without_summing(
    symbol, major, minor, expected, sign
):
    text = f"{sign}{symbol}{major} and {minor} cents"
    result = f"{sign}{symbol}{expected}"
    assert EnglishWordToDigitsNumberNormalizer()(text) == result
    # Reverse output must retain the same amount and currency.
    assert EnglishWordToDigitsNumberNormalizer()(EnglishDigitsToWordsNumberNormalizer()(result)) == result


def test_cent_combination_keeps_adjacent_punctuation_and_other_amounts():
    text = "pay $1 and 105 cents, then CAD2 and five cents!"
    assert EnglishWordToDigitsNumberNormalizer()(text) == "pay $1 and ¢105, then CAD2.05!"
