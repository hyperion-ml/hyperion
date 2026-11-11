"""Tests for explicitly identified Japanese-yen amounts in Korean."""

from hyperion.text_norm.korean_number_normalizer import (
    KoreanDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.korean_text_normalizer import KoreanTextNormalizer


def test_korean_expands_explicit_jpy_whole_yen_amounts() -> None:
    normalize = KoreanDigitsToWordsNumberNormalizer()
    cases = {
        "JPY 1": "일 엔",
        "1 JPY": "일 엔",
        "JPY 1,000": "천 엔",
        "−JPY 100": "마이너스 백 엔",
        "JPY 0": "영 엔",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source


def test_korean_preserves_ambiguous_and_unsupported_jpy_amounts() -> None:
    normalize = KoreanDigitsToWordsNumberNormalizer()
    for source in ("¥100", "JPY 1.00", "JPY 01", "JPY 1,00", "+JPY 1"):
        assert normalize(source) == source


def test_korean_text_pipeline_expands_explicit_jpy() -> None:
    normalize = KoreanTextNormalizer()
    assert normalize("가격은 JPY 1,000입니다.") == "가격은 천 엔입니다"
