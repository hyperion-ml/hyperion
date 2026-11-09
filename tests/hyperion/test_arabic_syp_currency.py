"""Regression coverage for Syrian pound rendering in Arabic."""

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
        ("SYP 0", "صفر ليرة سورية"),
        ("SYP 1", "ليرة سورية واحدة"),
        ("SYP 2", "ليرتان سوريتان"),
        ("SYP 3", "ثلاث ليرات سورية"),
        ("SYP 11", "إحدى عشرة ليرةً سوريةً"),
        ("SYP 1.01", "ليرة سورية واحدة و قرش واحد"),
        ("SYP 2.02", "ليرتان سوريتان و قرشان"),
        ("SYP 0.50", "صفر ليرة سورية و خمسون قرشاً"),
        ("SYP 1.001", "SYP 1.001"),
        ("-SYP 1.01", "سالب ليرة سورية واحدة و قرش واحد"),
    ],
)
def test_syrian_pound_amounts(normalizer, text, expected):
    assert normalizer(text) == expected


def test_syrian_pound_code_is_case_insensitive(normalizer):
    assert normalizer("syp 1.01") == "ليرة سورية واحدة و قرش واحد"
