"""Sourced whole-rupee amounts in Sanskrit normalization."""

from hyperion.text_norm.sanskrit_number_normalizer import (
    SanskritDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.sanskrit_text_normalizer import SanskritTextNormalizer


def test_sanskrit_expands_independently_attested_inr_amounts() -> None:
    normalize = SanskritDigitsToWordsNumberNormalizer()
    examples = {
        "INR 1": "एकं रूप्यकम्",
        "₹१": "एकं रूप्यकम्",
        "2 INR": "द्वे रूप्यके",
        "INR 4": "चत्वारि रूप्यकाणि",
        "₹5": "पञ्च रूप्यकाणि",
        "INR 7": "सप्त रूप्यकाणि",
        "INR 10": "दश रूप्यकाणि",
        "INR 20": "विंशतिरूप्यकाणि",
        "INR 100": "शतरूप्यकाणि",
        "INR 1,000": "सहस्ररूप्यकाणि",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source


def test_sanskrit_preserves_unvalidated_currency_and_numeric_forms() -> None:
    normalize = SanskritDigitsToWordsNumberNormalizer()
    for source in (
        "INR 3",
        "INR 01",
        "INR 1.50",
        "INR 12,34",
        "INR 1%",
        "USD 10",
        "2024-10-22",
    ):
        assert normalize(source) == source

    assert normalize("5") == "पञ्चन्"


def test_sanskrit_rupees_survive_the_text_normalizer_pipeline() -> None:
    normalize = SanskritTextNormalizer()
    assert normalize("मूल्यम्: INR 10") == "मूल्यम् दश रूप्यकाणि"
    assert normalize("₹3") == "₹3"
