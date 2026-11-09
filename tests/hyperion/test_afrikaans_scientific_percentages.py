"""Regression tests for Afrikaans scientific percentage normalization."""

from hyperion.text_norm.afrikaans_number_normalizer import (
    AfrikaansDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.afrikaans_text_normalizer import AfrikaansTextNormalizer


def test_afrikaans_scientific_percentages_append_persent():
    normalize = AfrikaansDigitsToWordsNumberNormalizer()
    text_normalize = AfrikaansTextNormalizer()
    examples = {
        "1e3%": "een maal met tien tot die mag van drie persent",
        "-2,5e+3%": (
            "negatief twee komma vyf maal met tien tot die mag van "
            "positief drie persent"
        ),
        "+3×10^-2％": (
            "positief drie maal met tien tot die mag van negatief twee persent"
        ),
    }
    for source, expected in examples.items():
        assert normalize(source) == expected
        assert text_normalize(source) == expected


def test_afrikaans_preserves_currency_attached_and_invalid_scientific_percents():
    normalize = AfrikaansDigitsToWordsNumberNormalizer()
    for source in (
        "R 5e3%",
        "5e3% ZAR",
        "R1e3%",
        "1e+%",
        "01e3%",
        "1e3%%",
    ):
        assert normalize(source) == source
