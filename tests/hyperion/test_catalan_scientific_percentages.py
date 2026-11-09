"""Scientific percentage readings in the Catalan normalizer."""

from hyperion.text_norm.catalan_number_normalizer import (
    CatalanDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.catalan_text_normalizer import CatalanTextNormalizer


def test_catalan_scientific_percentages():
    normalize = CatalanDigitsToWordsNumberNormalizer()
    text_normalize = CatalanTextNormalizer()
    examples = {
        "5e2%": "cinc per deu elevat a dos per cent",
        "−1,5e2%": "menys un coma cinc per deu elevat a dos per cent",
        "5×10^-2%": "cinc per deu elevat a menys dos per cent",
        "+3e+2%": "més tres per deu elevat a més dos per cent",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source
        assert text_normalize(source) == expected, source


def test_catalan_scientific_percentages_preserve_unsupported_forms():
    normalize = CatalanDigitsToWordsNumberNormalizer()
    text_normalize = CatalanTextNormalizer()
    for source in (
        "EUR 5e2%",
        "5e1000000000000000001%",
        "5e%",
    ):
        assert normalize(source) == source, source
        assert text_normalize(source) == source.lower(), source
