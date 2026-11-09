"""Scaled New Zealand dollar amounts in te reo Māori."""

from hyperion.text_norm.maori_number_normalizer import (
    MaoriDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.maori_text_normalizer import MaoriTextNormalizer


def test_maori_explicit_nzd_scaled_amounts():
    normalize = MaoriDigitsToWordsNumberNormalizer()
    examples = {
        "NZD 3 million": "toru miriona tāra",
        "NZD 3 miriona": "toru miriona tāra",
        "3 miriona NZD": "toru miriona tāra",
        "NZ$3,000,000": "toru miriona tāra",
        "−NZD 3 million": "toru miriona tāra tōraro",
        "NZD 1.5 million": "kotahi miriona e rima rau mano tāra",
        "NZD 1.0000001 million": ("kotahi miriona tāra tekau hēneti"),
        "AUD 3 million": "toru miriona tāra Ahitereiria",
        "3 miriona AUD": "toru miriona tāra Ahitereiria",
        "−AUD 3 million": "toru miriona tāra Ahitereiria tōraro",
    }
    for expression, expected in examples.items():
        assert normalize(expression) == expected, expression


def test_maori_scaled_nzd_protects_unsupported_forms_and_text_pipeline():
    normalize = MaoriDigitsToWordsNumberNormalizer()
    for expression in (
        "NZD 01 million",
        "NZD 1.000000000001 billion",
        "NZD 1.234567891 million",
        "NZD 1.5 trillion",
        "AUD 1.0000000001 million",
        "NZD 1.5 million 2",
    ):
        assert normalize(expression) == expression

    assert MaoriTextNormalizer()("NZD 3 miriona") == "toru miriona tāra"
    assert MaoriTextNormalizer()("AUD 3 miriona") == "toru miriona tāra Ahitereiria"
