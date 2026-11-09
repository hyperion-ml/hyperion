"""Regression coverage for Yemeni rial rendering in Arabic."""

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
        ("YER 0", "صفر ريال يمني"),
        ("YER 1", "ريال يمني واحد"),
        ("YER 2", "ريالان يمنيان"),
        ("YER 3", "ثلاثة ريالات يمنية"),
        ("YER 11", "أحد عشر ريالاً يمنياً"),
        ("YER 1.01", "ريال يمني واحد و فلس واحد"),
        ("YER 2.02", "ريالان يمنيان و فلسان"),
        ("YER 0.50", "صفر ريال يمني و خمسون فلساً"),
        ("YER 1.001", "YER 1.001"),
        ("-YER 1.01", "سالب ريال يمني واحد و فلس واحد"),
    ],
)
def test_yemeni_rial_amounts(normalizer, text, expected):
    assert normalizer(text) == expected


def test_yemeni_rial_code_is_case_insensitive(normalizer):
    assert normalizer("yer 1.01") == "ريال يمني واحد و فلس واحد"
