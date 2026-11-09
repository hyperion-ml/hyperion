"""Regression coverage for Iraqi dinar rendering in Arabic."""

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
        ("IQD 0", "صفر دينار عراقي"),
        ("IQD 1", "دينار عراقي واحد"),
        ("IQD 2", "ديناران عراقيان"),
        ("IQD 3", "ثلاثة دنانير عراقية"),
        ("IQD 11", "أحد عشر ديناراً عراقياً"),
        ("IQD 1.001", "دينار عراقي واحد و فلس واحد"),
        ("IQD 2.002", "ديناران عراقيان و فلسان"),
        ("IQD 0.500", "صفر دينار عراقي و خمسمائة فلس"),
        ("IQD 1.0001", "IQD 1.0001"),
        ("-IQD 1.001", "سالب دينار عراقي واحد و فلس واحد"),
    ],
)
def test_iraqi_dinar_amounts(normalizer, text, expected):
    assert normalizer(text) == expected


def test_iraqi_dinar_code_is_case_insensitive(normalizer):
    assert normalizer("iqd 1.001") == "دينار عراقي واحد و فلس واحد"
