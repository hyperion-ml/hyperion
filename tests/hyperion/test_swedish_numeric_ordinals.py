"""Tests for Swedish numeric ordinal abbreviations."""

from hyperion.text_norm.swedish_number_normalizer import (
    SwedishDigitsToWordsNumberNormalizer,
)


def test_swedish_numeric_ordinals_with_colon_suffixes():
    normalize = SwedishDigitsToWordsNumberNormalizer()
    examples = {
        "1:a": "första",
        "2:a": "andra",
        "3:e": "tredje",
        "4:e": "fjärde",
        "8:e": "åttonde",
        "11:e": "elfte",
        "20:e": "tjugonde",
        "21:a": "tjugoförsta",
        "22:a": "tjugoandra",
        "23:e": "tjugotredje",
        "31:a": "trettioförsta",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected


def test_swedish_numeric_ordinals_preserve_non_ordinals_and_invalid_suffixes():
    normalize = SwedishDigitsToWordsNumberNormalizer()
    for text in (
        "0:e",
        "01:a",
        "2:e",
        "3:a",
        "32:a",
        "1:x",
        "1:A",
        "2024-01-02",
        "10:30",
        "EUR 1:a",
        "1:a EUR",
    ):
        assert normalize(text) == text


def test_swedish_numeric_ordinals_keep_surrounding_text():
    normalize = SwedishDigitsToWordsNumberNormalizer()
    assert normalize("den 21:a kongressen") == "den tjugoförsta kongressen"
