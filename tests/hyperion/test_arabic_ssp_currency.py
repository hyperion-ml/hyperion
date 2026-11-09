"""Regression coverage for South Sudanese pound rendering in Arabic."""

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
        ("SSP 0", "صفر جنيه جنوب السودان"),
        ("SSP 1", "جنيه جنوب السودان واحد"),
        ("SSP 2", "جنيهان من جنوب السودان"),
        ("SSP 3", "ثلاثة جنيهات جنوب السودان"),
        ("SSP 11", "أحد عشر جنيهاً من جنوب السودان"),
        ("SSP 1.01", "جنيه جنوب السودان واحد و قرش واحد"),
        ("SSP 2.02", "جنيهان من جنوب السودان و قرشان"),
        ("SSP 0.50", "صفر جنيه جنوب السودان و خمسون قرشاً"),
        ("SSP 1.001", "SSP 1.001"),
        ("-SSP 1.01", "سالب جنيه جنوب السودان واحد و قرش واحد"),
    ],
)
def test_south_sudanese_pound_amounts(normalizer, text, expected):
    assert normalizer(text) == expected


def test_south_sudanese_pound_code_is_case_insensitive(normalizer):
    assert normalizer("ssp 1.01") == "جنيه جنوب السودان واحد و قرش واحد"
