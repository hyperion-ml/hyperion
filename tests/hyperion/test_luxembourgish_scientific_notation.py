"""Scientific literals use sourced Luxembourgish math vocabulary."""

from hyperion.text_norm.luxembourgish_number_normalizer import (
    LuxembourgishDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.luxembourgish_text_normalizer import (
    LuxembourgishTextNormalizer,
)


def test_luxembourgish_scientific_notation_reads_mantissa_and_signed_exponent() -> None:
    normalize = LuxembourgishDigitsToWordsNumberNormalizer()
    examples = {
        "2e3": "zwee mol zéng erhéicht op d'Muecht dräi",
        "2,5e-3": "zwee komma fënnef mol zéng erhéicht op d'Muecht minus dräi",
        "-1,05E+2": (
            "minus eent komma null fënnef mol zéng erhéicht op d'Muecht plus zwee"
        ),
        "1.2×10^3": "eent komma zwee mol zéng erhéicht op d'Muecht dräi",
        "2 x 10**3": "zwee mol zéng erhéicht op d'Muecht dräi",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected


def test_luxembourgish_scientific_notation_preserves_unsupported_literals() -> None:
    normalize = LuxembourgishDigitsToWordsNumberNormalizer()
    for source in (
        "0e3",
        "10e3",
        "0,5e3",
        "02e3",
        "2e",
        "2e+",
        "2e1000000000",
        "EUR 2e3",
        "2e3 EUR",
        "2e3%",
    ):
        assert normalize(source) == source


def test_luxembourgish_text_pipeline_normalizes_scientific_literal() -> None:
    assert LuxembourgishTextNormalizer()("D'Distanz ass 2,5e-3 Meter.") == (
        "d distanz ass zwee komma fënnef mol zéng erhéicht op d Muecht minus dräi meter"
    )
