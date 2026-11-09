"""Tests for sourced Sanskrit sign prefixes on supported expressions."""

import pytest

from hyperion.text_norm.sanskrit_number_normalizer import (
    SanskritDigitsToWordsNumberNormalizer,
)


@pytest.fixture
def normalizer():
    return SanskritDigitsToWordsNumberNormalizer()


@pytest.mark.parametrize(
    "text, expected",
    [
        ("-5", "ऋण पञ्चन्"),
        ("−5", "ऋण पञ्चन्"),
        ("+5", "धन पञ्चन्"),
        ("-50%", "ऋण पञ्चाशत्-प्रतिशतं"),
        ("+5%", "धन पञ्च-प्रतिशतं"),
        ("-₹ 5", "ऋण पञ्च रूप्यकाणि"),
        ("+5 INR", "धन पञ्च रूप्यकाणि"),
        ("-INR 1", "ऋण एकं रूप्यकम्"),
        ("+INR 1", "धन एकं रूप्यकम्"),
    ],
)
def test_signed_sourced_sanskrit_forms(normalizer, text, expected):
    assert normalizer(text) == expected


@pytest.mark.parametrize(
    "text",
    ["-101", "+6%", "-3 INR", "--5", "-+5", "3-5"],
)
def test_unsupported_or_ambiguous_signed_forms_are_preserved(normalizer, text):
    assert normalizer(text) == text
