"""Regression tests for Hausa scientific percentage normalization."""

from hyperion.text_norm.hausa_number_normalizer import (
    HausaDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.hausa_text_normalizer import HausaTextNormalizer


def test_hausa_scientific_percentages_use_the_sourced_kashi_frame():
    normalize = HausaDigitsToWordsNumberNormalizer()
    text_normalize = HausaTextNormalizer()
    examples = {
        "1e3%": "kashi ɗaya sau goma zuwa ikon uku cikin ɗari",
        "-2.5e-3%": (
            "korau kashi biyu da digo biyar sau goma zuwa ikon korau uku " "cikin ɗari"
        ),
        "1,5×10^2％": "kashi ɗaya da digo biyar sau goma zuwa ikon biyu cikin ɗari",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected
        assert text_normalize(source) == expected


def test_hausa_preserves_currency_attached_and_invalid_scientific_percents():
    normalize = HausaDigitsToWordsNumberNormalizer()
    for source in (
        "NGN 5e3%",
        "5e3% GHS",
        "XOF 5e3%",
        "5e3% CFA",
        "+3e2%",
        "1e+%",
        "1e3%%",
    ):
        assert normalize(source) == source
