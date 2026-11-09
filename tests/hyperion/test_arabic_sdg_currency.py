"""Regression coverage for Sudanese pound rendering in Arabic."""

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
        ("SDG 0", "صفر جنيه سوداني"),
        ("SDG 1", "جنيه سوداني واحد"),
        ("SDG 2", "جنيهان سودانيان"),
        ("SDG 3", "ثلاثة جنيهات سودانية"),
        ("SDG 11", "أحد عشر جنيهاً سودانياً"),
        ("SDG 1.01", "جنيه سوداني واحد و قرش واحد"),
        ("SDG 2.02", "جنيهان سودانيان و قرشان"),
        ("SDG 0.50", "صفر جنيه سوداني و خمسون قرشاً"),
        ("SDG 1.001", "SDG 1.001"),
        ("-SDG 1.01", "سالب جنيه سوداني واحد و قرش واحد"),
    ],
)
def test_sudanese_pound_amounts(normalizer, text, expected):
    assert normalizer(text) == expected


def test_sudanese_pound_code_is_case_insensitive(normalizer):
    assert normalizer("sdg 1.01") == "جنيه سوداني واحد و قرش واحد"
