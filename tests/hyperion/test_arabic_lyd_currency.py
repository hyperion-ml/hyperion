"""Regression coverage for Libyan dinar rendering in Arabic."""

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
        ("LYD 0", "صفر دينار ليبي"),
        ("LYD 1", "دينار ليبي واحد"),
        ("LYD 2", "ديناران ليبيان"),
        ("LYD 3", "ثلاثة دنانير ليبية"),
        ("LYD 11", "أحد عشر ديناراً ليبياً"),
        ("LYD 1.001", "دينار ليبي واحد و درهم واحد"),
        ("LYD 2.003", "ديناران ليبيان و ثلاثة دراهم"),
        ("LYD 0.500", "صفر دينار ليبي و خمسمائة درهم"),
        ("-LYD 1.001", "سالب دينار ليبي واحد و درهم واحد"),
        ("LYD 1.0001", "LYD 1.0001"),
    ],
)
def test_libyan_dinar_amounts(normalizer, text, expected):
    assert normalizer(text) == expected


def test_libyan_dinar_code_is_case_insensitive(normalizer):
    assert normalizer("lyd 1.001") == "دينار ليبي واحد و درهم واحد"
