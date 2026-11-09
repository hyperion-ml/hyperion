"""Regression tests for Somali decimal percentage rendering.

The textbook examples establish decimal percentages including 18.75% and
7.25%; Qaamuus independently documents ``boqolkiiba`` and digitwise decimal
readings. The output uses those sourced constructions compositionally.
"""

from hyperion.text_norm.somali_number_normalizer import (
    SomaliDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.somali_text_normalizer import SomaliTextNormalizer


def test_somali_decimal_percentages_use_digitwise_decimal_reading() -> None:
    examples = {
        "18.75%": "boqolkiiba siddeed iyo toban dhibic toddoba shan",
        "7.25%": "boqolkiiba toddoba dhibic laba shan",
        "0.05%": "boqolkiiba eber dhibic eber shan",
    }
    digits_to_words = SomaliDigitsToWordsNumberNormalizer()
    text_normalizer = SomaliTextNormalizer()

    for numeral, expected in examples.items():
        assert digits_to_words(numeral) == expected
        assert text_normalizer(numeral) == expected


def test_somali_malformed_decimal_percentages_are_preserved() -> None:
    normalize = SomaliDigitsToWordsNumberNormalizer()
    for numeral in ("18.%", "18.1234567890123456789%", "01.5%"):
        assert normalize(numeral) == numeral
