"""Regression coverage for Moroccan dirham rendering in Arabic."""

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
        ("MAD 0", "صفر درهم مغربي"),
        ("MAD 1", "درهم مغربي واحد"),
        ("MAD 2", "درهمان مغربيان"),
        ("MAD 3", "ثلاثة دراهم مغربية"),
        ("MAD 11", "أحد عشر درهماً مغربياً"),
        ("MAD 1.01", "درهم مغربي واحد و سنتيم واحد"),
        ("MAD 2.02", "درهمان مغربيان و سنتيمان"),
        ("MAD 0.50", "صفر درهم مغربي و خمسون سنتيماً"),
        ("MAD 1.001", "MAD 1.001"),
        ("-MAD 1.01", "سالب درهم مغربي واحد و سنتيم واحد"),
    ],
)
def test_moroccan_dirham_amounts(normalizer, text, expected):
    assert normalizer(text) == expected


def test_moroccan_dirham_code_is_case_insensitive(normalizer):
    assert normalizer("mad 1.01") == "درهم مغربي واحد و سنتيم واحد"
