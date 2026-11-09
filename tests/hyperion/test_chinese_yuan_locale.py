"""Locale-aware Simplified Chinese yuan symbol tests."""

from hyperion.text_norm.chinese_number_normalizer import (
    ChineseDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.text_normalizer_factory import TextNormalizerFactory


def test_yuan_symbol_requires_mainland_chinese_locale():
    normalize = ChineseDigitsToWordsNumberNormalizer()
    assert normalize("¥100") == "¥100"
    assert normalize("￥100") == "￥100"

    mainland = ChineseDigitsToWordsNumberNormalizer(dialect="zh-CN")
    assert mainland("¥100") == "一百元"
    assert mainland("￥1,234.50") == "一千二百三十四元五角"
    assert mainland("−¥0.05") == "负五分钱"
    assert mainland("¥100.50") == "一百元五角"
    assert mainland("¥1.234") == "¥1.234"


def test_yuan_symbol_locale_flows_through_factory_and_text_normalizer():
    normalize = TextNormalizerFactory.create("zho", dialect="zh-CN")
    assert normalize("¥100") == "一百元"
    assert TextNormalizerFactory.create("zho", dialect="zh-TW")("¥100") == ("¥100")
