"""Scientific percentage readings in the Italian normalizer."""

from hyperion.text_norm.italian_number_normalizer import (
    ItalianDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.italian_text_normalizer import ItalianTextNormalizer


def test_italian_scientific_percentages():
    normalize = ItalianDigitsToWordsNumberNormalizer()
    text_normalize = ItalianTextNormalizer()
    examples = {
        "5e2%": "cinque per dieci elevato a due per cento",
        "−1,5e2%": "meno uno virgola cinque per dieci elevato a due per cento",
        "5×10^-2%": "cinque per dieci elevato a meno due per cento",
        "+3e+2%": "più tre per dieci elevato a più due per cento",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source
        assert text_normalize(source) == expected, source


def test_italian_scientific_percentages_preserve_unsupported_forms():
    normalize = ItalianDigitsToWordsNumberNormalizer()
    text_normalize = ItalianTextNormalizer()
    for source in (
        "EUR 5e2%",
        "CHF 5e2%",
        "5e1000000000000%",
        "5e%",
    ):
        assert normalize(source) == source, source
        assert text_normalize(source) == source.lower(), source
