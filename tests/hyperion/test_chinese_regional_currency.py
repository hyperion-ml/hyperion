"""Tests for code-qualified regional currencies in Mandarin normalization."""

from hyperion.text_norm.chinese_number_normalizer import (
    ChineseDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.chinese_text_normalizer import ChineseTextNormalizer


def test_chinese_regional_currency_codes_expand_whole_major_units():
    normalize = ChineseDigitsToWordsNumberNormalizer()
    examples = {
        "HKD 1": "一港元",
        "2 HKD": "二港元",
        "MOP 1": "一澳门元",
        "MYR 1,234": "一千二百三十四马来西亚林吉特",
        "SGD 2": "二新加坡元",
        "−TWD 1": "负一新台币",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source


def test_chinese_regional_currency_preserves_unsupported_forms():
    normalize = ChineseDigitsToWordsNumberNormalizer()
    for source in (
        "HKD 01",
        "HKD 12,34",
        "$12",
        "¥12",
    ):
        assert normalize(source) == source

    assert normalize("+SGD 5") == "正五新加坡元"

    assert normalize("HKD 1.50") == "一港元五十分"
    assert normalize("HKD 1,234.50") == "一千二百三十四港元五十分"
    assert ChineseTextNormalizer()("金额：HKD 1.50") == "金额 一港元五十分"
    assert ChineseTextNormalizer()("金额：SGD 2") == "金额 二新加坡元"
