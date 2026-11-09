"""Finite higher Yorùbá cardinal anchors from the 2025 multiplicands study."""

import pytest

from hyperion.text_norm.yoruba_number_normalizer import (
    YorubaDigitsToWordsNumberNormalizer,
    YorubaWordToDigitsNumberNormalizer,
)
from hyperion.text_norm.yoruba_text_normalizer import YorubaTextNormalizer


@pytest.mark.parametrize(
    ("digits", "words"),
    [
        (2_000_000, "ẹgbẹgbàá"),
        (5_000_000, "ẹ̀ẹ́dẹ́gbẹgbàáta"),
        (6_000_000, "ẹgbẹgbàáta"),
        (10_000_000, "ẹgbẹgbàárùn-ún"),
        (20_000_000, "ẹgbọ̀kẹ́"),
        (50_000_000, "ẹ̀ẹ́dẹ́gbọ̀kẹ́ta"),
        (60_000_000, "ẹgbọ̀kẹ́ta"),
        (100_000_000, "ẹgbọ̀kẹ́rùn-ún"),
        (200_000_000, "ẹgbẹgbẹ̀gbà"),
        (500_000_000, "ẹ̀ẹ́dẹ́gbẹgbẹ̀gbẹ̀ta"),
        (600_000_000, "ẹgbẹgbẹ̀gbẹ̀ta"),
        (1_000_000_000, "ẹgbẹgbẹ̀gbẹ̀rún"),
        (2_000_000_000, "ẹgbẹgbẹ̀gbàá"),
        (6_000_000_000, "ẹgbẹgbẹ̀gbàáta"),
        (10_000_000_000, "ẹgbẹgbẹ̀gbàárùn-ún"),
        (16_000_000_000, "ẹgbẹgbẹ̀gbàájọ"),
        (20_000_000_000, "ẹgbẹgbọ̀kẹ́"),
        (200_000_000_000, "ẹgbẹgbẹ̀gbẹ̀gba"),
        (1_000_000_000_000, "ẹgbẹgbẹgbẹ̀gbẹ̀rún"),
    ],
)
def test_yoruba_large_cardinal_anchors(digits: int, words: str) -> None:
    """Check exact values and spellings listed by the independent source."""
    assert YorubaDigitsToWordsNumberNormalizer()(str(digits)) == words
    assert YorubaWordToDigitsNumberNormalizer()(words) == str(digits)


def test_yoruba_large_cardinal_gaps_and_currency_boundary_are_preserved() -> None:
    normalize = YorubaDigitsToWordsNumberNormalizer()
    assert normalize("1,100,000") == "1,100,000"
    assert normalize("5,000,000,000") == "5,000,000,000"
    assert normalize("NGN 2,000,000") == "NGN 2,000,000"


def test_yoruba_text_normalizer_expands_validated_large_anchor() -> None:
    assert YorubaTextNormalizer()("1000000000") == "ẹgbẹgbẹ̀gbẹ̀rún"
