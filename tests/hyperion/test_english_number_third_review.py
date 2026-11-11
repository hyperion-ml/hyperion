"""Scientific notation regressions from the third English number review."""

import pytest

from hyperion.text_norm import EnglishTextNormalizer
from hyperion.text_norm.english_number_normalizers import (
    EnglishWordToDigitsNumberNormalizer,
    EnglishDigitsToWordsNumberNormalizer,
)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("minus $2 times ten to the third", "-$2e3"),
        ("negative CHF2 times ten to the third", "-CHF2e3"),
        ("plus $2 times ten to the third", "+$2e3"),
        ("positive €2 times ten to the minus third", "+€2e-3"),
        ("minus $2 times ten to the third dollars", "-$2e3"),
        ("pay minus $2 times ten to the third, today", "pay -$2e3, today"),
        ("minus two times ten to the third", "-2e3"),
    ],
)
def test_signed_spoken_scientific_currencies(text, expected):
    assert EnglishWordToDigitsNumberNormalizer()(text) == expected
    normalize = EnglishTextNormalizer(
        standardize_numbers_words_to_digits=True,
        standardize_numbers_digits_to_words=False,
        remove_punctuation=False,
    )
    assert normalize(text) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("1e03", "one times ten to the power of three"),
        ("1e-03", "one times ten to the power of minus three"),
        ("1e+03", "one times ten to the power of plus three"),
        ("1e000", "one times ten to the power of zero"),
        ("1e-00", "one times ten to the power of minus zero"),
        ("١e٠٣", "one times ten to the power of three"),
        ("$1e03", "one times ten to the power of three dollars"),
        ("1.05e03%", "one point zero five times ten to the power of three percent"),
        ("001e03", "001e03"),
        ("1e1000000000000", "1e1000000000000"),
    ],
)
def test_padded_scientific_exponents(text, expected):
    assert EnglishDigitsToWordsNumberNormalizer()(text) == expected
    assert EnglishTextNormalizer()(text) == expected
