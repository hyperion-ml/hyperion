"""Regression coverage for Lebanese pound rendering in Arabic."""

import pytest

from hyperion.text_norm.arabic_number_normalizer import (
    ArabicDigitsToWordsNumberNormalizer,
)


@pytest.fixture
def normalizer():
    return ArabicDigitsToWordsNumberNormalizer()


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("LBP 0", "صفر ليرة لبنانية"),
        ("LBP 1", "ليرة لبنانية واحدة"),
        ("LBP 2", "ليرتان لبنانيتان"),
        ("LBP 3", "ثلاث ليرات لبنانية"),
        ("LBP 11", "إحدى عشرة ليرةً لبنانيةً"),
        ("LBP 100", "مائة ليرة لبنانية"),
        ("LBP 1.00", "LBP 1.00"),
        ("LBP 1.01", "LBP 1.01"),
        ("-LBP 1", "سالب ليرة لبنانية واحدة"),
    ],
)
def test_lebanese_pound_amounts(normalizer, text, expected):
    assert normalizer(text) == expected


def test_lebanese_pound_code_is_case_insensitive(normalizer):
    assert normalizer("lbp 1") == "ليرة لبنانية واحدة"
