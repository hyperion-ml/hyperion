"""Tests for decimal readings of explicitly identified Icelandic krónur."""

from hyperion.text_norm.icelandic_number_normalizer import (
    IcelandicDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.icelandic_text_normalizer import IcelandicTextNormalizer


def test_icelandic_decimal_isk_amounts_are_read_as_decimal_kronur():
    normalize = IcelandicDigitsToWordsNumberNormalizer()
    normalize_text = IcelandicTextNormalizer()
    examples = {
        "ISK 1,5": "ein komma fimm krónur",
        "ISK 1,05": "ein komma núll fimm krónur",
        "21,50 ISK": "tuttugu og ein komma fimm núll krónur",
        "ISK 1.234,50": (
            "eitt þúsund tvö hundruð þrjátíu og fjórar komma fimm núll krónur"
        ),
        "−ISK 2,5": "mínus tvær komma fimm krónur",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source
        assert normalize_text(source) == expected, source


def test_icelandic_decimal_isk_preserves_invalid_or_ambiguous_amounts():
    normalize = IcelandicDigitsToWordsNumberNormalizer()
    for source in (
        "ISK 01,5",
        "ISK 1,1234567890123456789",
        "ISK 1.23,5",
        "ISK 1,5 USD",
        "ISK 1,5+2",
    ):
        assert normalize(source) == source, source
