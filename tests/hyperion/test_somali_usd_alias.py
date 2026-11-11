"""Tests for qualified US-dollar aliases in Somali normalization."""

from hyperion.text_norm.somali_number_normalizer import (
    SomaliDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.somali_text_normalizer import SomaliTextNormalizer


def test_somali_us_dollar_code_and_qualified_symbol_are_equivalent():
    normalize = SomaliDigitsToWordsNumberNormalizer()

    assert normalize("USD 12.50") == "laba iyo toban doolar iyo konton senti"
    assert normalize("US$12.50") == "laba iyo toban doolar iyo konton senti"
    assert normalize("12.50 US$") == "laba iyo toban doolar iyo konton senti"
    assert normalize("$12.50") == "$12.50"
    assert normalize("US$12.50.3") == "US$12.50.3"


def test_somali_text_normalizer_expands_qualified_us_dollar_symbol():
    assert SomaliTextNormalizer()("Qiimuhu waa US$12.50.") == (
        "qiimuhu waa laba iyo toban doolar iyo konton senti"
    )
