"""Sourced mathematical vocabulary for Turkmen scientific notation."""

from hyperion.text_norm.turkmen_number_normalizer import (
    TurkmenDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.turkmen_text_normalizer import TurkmenTextNormalizer


def test_turkmen_scientific_notation_preserves_exponent_and_precision():
    normalize = TurkmenDigitsToWordsNumberNormalizer()

    # The 2024 Turkmen mathematics glossary defines köpeltmek (multiplication)
    # and dereje (power/exponent); the mantissa and exponent remain explicit.
    assert normalize("1e3") == "bir köpeltmek on dereje üç"
    assert normalize("1,5e-2") == ("bir otur bäş köpeltmek on dereje otrisatel iki")
    assert normalize("+2,05 × 10^+6") == (
        "položitel iki otur nol bäş köpeltmek on dereje položitel alty"
    )


def test_turkmen_scientific_notation_preserves_unsupported_literals():
    normalize = TurkmenDigitsToWordsNumberNormalizer()

    for source in (
        "10e2",  # Normalized scientific mantissas must be between 1 and 10.
        "1.5e2",  # Turkmen uses comma decimals; period meaning is ambiguous.
        "1e1000000000000",  # Exponent exceeds the supported cardinal renderer.
        "1e+",  # Malformed exponent.
        "2024-01-02",  # Date.
    ):
        assert normalize(source) == source

    # Explicit TMT scientific forms compose the validated scientific reading
    # with the sourced manat currency name.
    assert normalize("TMT 1e3") == "bir köpeltmek on dereje üç manat"


def test_turkmen_text_normalizer_keeps_scientific_notation_intact_until_expansion():
    normalize = TurkmenTextNormalizer()
    assert normalize("1,5e-2") == ("bir otur bäş köpeltmek on dereje otrisatel iki")
