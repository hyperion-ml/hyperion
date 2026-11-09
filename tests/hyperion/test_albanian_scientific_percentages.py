"""Regression tests for Albanian scientific percentage normalization."""

from hyperion.text_norm.albanian_number_normalizer import (
    AlbanianDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.albanian_text_normalizer import AlbanianTextNormalizer


def test_albanian_scientific_percentages_append_per_qind():
    normalize = AlbanianDigitsToWordsNumberNormalizer()
    text_normalize = AlbanianTextNormalizer()
    examples = {
        "1e3%": "një shumëzuar me dhjetë në fuqi të tre për qind",
        "−1,25e−3%": (
            "minus një presje njëzet e pesë shumëzuar me dhjetë në fuqi të "
            "minus tre për qind"
        ),
        "+3.5×10^2％": (
            "plus tre presje pesë shumëzuar me dhjetë në fuqi të dy për qind"
        ),
    }
    for source, expected in examples.items():
        assert normalize(source) == expected
        assert text_normalize(source) == expected


def test_albanian_preserves_currency_attached_and_invalid_scientific_percents():
    normalize = AlbanianDigitsToWordsNumberNormalizer()
    for source in (
        "EUR 5e3%",
        "5e3% EUR",
        "ALL 5e3%",
        "5e3% RSD",
        "MKD 5e3%",
        "1e+%",
        "01e3%",
        "1e3%%",
    ):
        assert normalize(source) == source
