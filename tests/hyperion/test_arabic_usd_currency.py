"""Regression coverage for explicitly marked US dollars in Arabic."""

import pytest

from hyperion.text_norm.arabic_number_normalizer import (
    ArabicDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.arabic_text_normalizer import ArabicTextNormalizer


@pytest.fixture
def normalizer():
    return ArabicDigitsToWordsNumberNormalizer()


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("USD 0", "صفر دولار أمريكي"),
        ("USD 1", "دولار أمريكي واحد"),
        ("USD 2", "دولاران أمريكيان"),
        ("USD 3", "ثلاثة دولارات أمريكية"),
        ("USD 11", "أحد عشر دولاراً أمريكياً"),
        ("USD 1.01", "دولار أمريكي واحد و سنت واحد"),
        ("USD 2.02", "دولاران أمريكيان و سنتان"),
        ("USD 3.05", "ثلاثة دولارات أمريكية و خمس سنتات"),
        ("US$ 1.50", "دولار أمريكي واحد و خمسون سنتاً"),
        ("−USD 1.50", "سالب دولار أمريكي واحد و خمسون سنتاً"),
        ("usd 1.01", "دولار أمريكي واحد و سنت واحد"),
        ("$1.50", "$1.50"),
        ("USD 1.001", "USD 1.001"),
    ],
)
def test_usd_amounts(normalizer, text, expected):
    assert normalizer(text) == expected


def test_usd_amounts_in_text_pipeline():
    normalize = ArabicTextNormalizer()
    assert normalize("السعر USD 1.01.") == "السعر دولار أمريكي واحد و سنت واحد"
    assert normalize("السعر $ 1.50") == "السعر $ 1.50"
