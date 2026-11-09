"""Regression coverage for Algerian dinar rendering in Arabic."""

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
        ("DZD 0", "صفر دينار جزائري"),
        ("DZD 1", "دينار جزائري واحد"),
        ("DZD 2", "ديناران جزائريان"),
        ("DZD 3", "ثلاثة دنانير جزائرية"),
        ("DZD 11", "أحد عشر ديناراً جزائرياً"),
        ("DZD 1.01", "دينار جزائري واحد و سنتيم واحد"),
        ("DZD 2.02", "ديناران جزائريان و سنتيمان"),
        ("DZD 0.50", "صفر دينار جزائري و خمسون سنتيماً"),
        ("DZD 1.001", "DZD 1.001"),
        ("-DZD 1.01", "سالب دينار جزائري واحد و سنتيم واحد"),
    ],
)
def test_algerian_dinar_amounts(normalizer, text, expected):
    assert normalizer(text) == expected


def test_algerian_dinar_code_is_case_insensitive(normalizer):
    assert normalizer("dzd 1.01") == "دينار جزائري واحد و سنتيم واحد"
