"""Tests for explicitly identified U.S. dollar amounts in Korean."""

from hyperion.text_norm.korean_number_normalizer import (
    KoreanDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.korean_text_normalizer import KoreanTextNormalizer


def test_korean_explicit_usd_amounts() -> None:
    """Render USD with Korean major and minor unit names."""
    normalize = KoreanDigitsToWordsNumberNormalizer()
    cases = {
        "USD 10.50": "십 미국 달러 오십 센트",
        "10.50 USD": "십 미국 달러 오십 센트",
        "US$ 1.01": "일 미국 달러 일 센트",
        "−USD 0.05": "마이너스 영 미국 달러 오 센트",
        "USD 12.00": "십이 미국 달러",
        "USD 1,234.56": "천이백삼십사 미국 달러 오십육 센트",
        "USD 1": "일 미국 달러",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source


def test_korean_usd_preserves_ambiguous_or_unsupported_amounts() -> None:
    """Keep unqualified symbols, invalid grouping, and unsupported precision."""
    normalize = KoreanDigitsToWordsNumberNormalizer()
    for source in (
        "$10.50",
        "USD 01.50",
        "USD 1,23.50",
        "USD 1.234",
        "+USD 1.00",
        "USD 1+2",
        "USD 1e3",
        "1e3 USD",
    ):
        assert normalize(source) == source


def test_korean_text_normalizer_expands_explicit_usd() -> None:
    """Verify USD expansion survives the full Korean text pipeline."""
    normalize = KoreanTextNormalizer()
    assert normalize("가격은 USD 10.50입니다.") == "가격은 십 미국 달러 오십 센트입니다"
