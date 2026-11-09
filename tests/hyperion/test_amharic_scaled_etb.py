"""Regression tests for Amharic birr amounts with scale words."""

from hyperion.text_norm.amharic_number_normalizer import (
    AmharicDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.amharic_text_normalizer import AmharicTextNormalizer


def test_amharic_scaled_birr_uses_exact_scale_and_currency_values():
    normalize = AmharicDigitsToWordsNumberNormalizer()
    examples = {
        "ETB 1.5 ሚሊዮን": "አንድ ሚሊዮን አምስት መቶ ሺህ ብር",
        "1.5 ሚሊዮን ብር": "አንድ ሚሊዮን አምስት መቶ ሺህ ብር",
        "Br 1.5 ሚሊዮን ብር": "አንድ ሚሊዮን አምስት መቶ ሺህ ብር",
        "−Br 0.5 ቢሊዮን": "አሉታዊ አምስት መቶ ሚሊዮን ብር",
        "ETB 0.000001 ሚሊዮን": "አንድ ብር",
        "ETB 1.00000001 ሚሊዮን": "አንድ ሚሊዮን ብር ከአንድ ሳንቲም",
        "ETB 1.00000000001 ቢሊዮን": ("አንድ ቢሊዮን ብር ከአንድ ሳንቲም"),
        "ETB 1,5 ሚሊዮን": "ETB 1,5 ሚሊዮን",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source


def test_amharic_scaled_birr_preserves_invalid_or_out_of_range_amounts():
    normalize = AmharicDigitsToWordsNumberNormalizer()
    for source in (
        "ETB 01 ሚሊዮን",
        "ETB 1.000000001 ሚሊዮን",
        "ETB 1000 ቢሊዮን",
        "ETB 1.5 million",
        "ETB 1,5 ሚሊዮን",
    ):
        assert normalize(source) == source, source


def test_amharic_scaled_birr_runs_through_text_normalizer():
    normalize = AmharicTextNormalizer()
    assert normalize("ዋጋው ETB 1.5 ሚሊዮን ነው።") == ("ዋጋው አንድ ሚሊዮን አምስት መቶ ሺህ ብር ነው")


def test_amharic_currency_arithmetic_is_preserved_atomically():
    normalize = AmharicDigitsToWordsNumberNormalizer()
    for source in (
        "ETB 1+2",
        "ETB 1 - 2",
        "1+2 ETB",
        "ETB 1 ሚሊዮን + 2",
    ):
        assert normalize(source) == source, source
