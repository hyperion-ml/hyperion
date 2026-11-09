"""Coverage for sourced Nepali numeric ordinal spellings."""

from hyperion.text_norm.nepali_number_normalizer import (
    NepaliDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.nepali_text_normalizer import NepaliTextNormalizer


def test_nepali_numeric_ordinals_follow_sourced_forms() -> None:
    """Expand explicit ordinal markers through the independently attested range."""
    normalize = NepaliDigitsToWordsNumberNormalizer()
    examples = {
        "१औँ": "पहिलो",
        "2औँ": "दोस्रो",
        "३ औँ": "तेस्रो",
        "4औँ": "चौथो",
        "5औँ": "पाँचौँ",
        "6औँ": "छैटौँ",
        "9औँ": "नवौँ",
        "12औँ": "बाह्रौँ",
        "32औँ": "बत्तिसौँ",
        "59औँ": "उनन्साठिऔँ",
        "60औँ": "साठिऔँ",
        "61औँ": "एकसट्ठिऔँ",
        "100औँ": "सयौँ",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected


def test_nepali_text_normalizer_handles_numeric_ordinals_atomically() -> None:
    """Convert sourced numeric ordinals and preserve unsupported marked forms."""
    normalize = NepaliTextNormalizer()
    assert normalize("१२औँ अङ्क प्रकाशित भयो।") == ("बाह्रौँ अङ्क प्रकाशित भयो")
    assert normalize("१७ औँ अङ्क") == "सत्रौँ अङ्क"
    for source in ("0औँ", "101औँ", "01औँ", "1.5औँ", "1,000औँ"):
        assert normalize(source) == source.lower()
