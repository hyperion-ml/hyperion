"""Regression tests for Hindi scientific percentages."""

from hyperion.text_norm.hindi_number_normalizer import (
    HindiDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.hindi_text_normalizer import HindiTextNormalizer


def test_hindi_scientific_percentages_preserve_exponents_and_signs():
    normalize = HindiDigitsToWordsNumberNormalizer()
    text_normalize = HindiTextNormalizer()
    examples = {
        "1e3%": "एक गुणा दस की घात तीन प्रतिशत",
        "-2.5e+3%": "माइनस दो दशमलव पाँच गुणा दस की घात धनात्मक तीन प्रतिशत",
        "+3×10^-2％": "धनात्मक तीन गुणा दस की घात ऋणात्मक दो प्रतिशत",
        "१e२%": "एक गुणा दस की घात दो प्रतिशत",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source
        assert text_normalize(source) == expected, source


def test_hindi_scientific_percentages_preserve_currency_and_invalid_forms():
    normalize = HindiDigitsToWordsNumberNormalizer()
    for source in (
        "INR 5e3%",
        "5e3% USD",
        "1e+%",
        "01e3%",
    ):
        assert normalize(source) == source

    assert HindiTextNormalizer()("INR 5e3% and 5e3% USD") == "inr 5e3% and 5e3% usd"
