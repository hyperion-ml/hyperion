"""Tests for Dutch numeric ordinal abbreviations."""

from hyperion.text_norm.dutch_number_normalizer import (
    DutchDigitsToWordsNumberNormalizer,
)


def test_dutch_numeric_ordinal_abbreviations():
    normalize = DutchDigitsToWordsNumberNormalizer()
    examples = {
        "1e": "eerste",
        "2e": "tweede",
        "3e": "derde",
        "4e": "vierde",
        "8e": "achtste",
        "11e": "elfde",
        "18e": "achttiende",
        "20e": "twintigste",
        "21e": "eenentwintigste",
        "22e": "tweeëntwintigste",
        "99e": "negenennegentigste",
        "1ste": "eerste",
        "2de": "tweede",
        "3de": "derde",
        "8ste": "achtste",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected


def test_dutch_numeric_ordinals_preserve_ambiguous_or_invalid_forms():
    normalize = DutchDigitsToWordsNumberNormalizer()
    for source in (
        "0e",
        "01e",
        "2ste",
        "3ste",
        "8de",
        "1E",
        "2024-01-02",
    ):
        assert normalize(source) == source

    # The ordinal recognizer must leave scientific notation to its own parser.
    assert normalize("1e3") == "een maal tien tot de macht drie"


def test_dutch_numeric_ordinals_preserve_surrounding_text():
    normalize = DutchDigitsToWordsNumberNormalizer()
    assert normalize("de 1e plaats") == "de eerste plaats"
