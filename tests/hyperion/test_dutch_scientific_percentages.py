"""Scientific percentage readings in the Dutch normalizer."""

from hyperion.text_norm.dutch_number_normalizer import (
    DutchDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.dutch_text_normalizer import DutchTextNormalizer


def test_dutch_scientific_percentages():
    normalize = DutchDigitsToWordsNumberNormalizer()
    text_normalize = DutchTextNormalizer()
    examples = {
        "5e2%": "vijf maal tien tot de macht twee procent",
        "−1,5e2%": "min een komma vijf maal tien tot de macht twee procent",
        "5×10^-2%": "vijf maal tien tot de macht min twee procent",
        "+3e+2%": "plus drie maal tien tot de macht plus twee procent",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source
        assert text_normalize(source) == expected, source


def test_dutch_scientific_percentages_preserve_unsupported_forms():
    normalize = DutchDigitsToWordsNumberNormalizer()
    text_normalize = DutchTextNormalizer()
    for source in (
        "EUR 5e2%",
        "USD 5e2%",
        "5e1000000000000%",
        "5e%",
    ):
        assert normalize(source) == source, source
        assert text_normalize(source) == source.lower(), source
