"""Tests for Korean rendering of explicitly identified Canadian dollars."""

from hyperion.text_norm.korean_number_normalizer import (
    KoreanDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.korean_text_normalizer import KoreanTextNormalizer


def test_korean_spells_cad_amounts_with_cldr_name():
    normalize = KoreanDigitsToWordsNumberNormalizer()
    examples = {
        "CAD 1": "일 캐나다 달러",
        "CA$ 10.50": "십 캐나다 달러 오십 센트",
        "1.05 CAD": "일 캐나다 달러 오 센트",
        "−CAD 0.01": "마이너스 영 캐나다 달러 일 센트",
        "CA$ 1,234.56": "천이백삼십사 캐나다 달러 오십육 센트",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected

    assert KoreanTextNormalizer()("가격은 CA$ 10.50입니다.") == (
        "가격은 십 캐나다 달러 오십 센트입니다"
    )


def test_korean_preserves_ambiguous_or_invalid_cad_amounts():
    normalize = KoreanDigitsToWordsNumberNormalizer()
    for source in (
        "$10.50",
        "CAD 01.50",
        "CAD 1.005",
        "CAD 1.234,56",
        "CAD 1+2",
        "+CAD 1.00",
    ):
        assert normalize(source) == source
