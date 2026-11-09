"""Regression tests for Malayalam scientific percentage normalization."""

from hyperion.text_norm.malayalam_number_normalizer import (
    MalayalamDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.malayalam_text_normalizer import MalayalamTextNormalizer


def test_malayalam_scientific_percentages_use_localized_reading():
    normalize = MalayalamDigitsToWordsNumberNormalizer()
    text_normalize = MalayalamTextNormalizer()
    examples = {
        "1e3%": "ഒന്ന് ഗുണനം പത്തിന്റെ ഘാതം മൂന്ന് ശതമാനം",
        "-2.5e+3%": (
            "മൈനസ് രണ്ട് ദശാംശം അഞ്ച് ഗുണനം പത്തിന്റെ ഘാതം " "പ്ലസ് മൂന്ന് ശതമാനം"
        ),
        "+3×10^-2％": ("പ്ലസ് മൂന്ന് ഗുണനം പത്തിന്റെ ഘാതം മൈനസ് രണ്ട് ശതമാനം"),
    }
    for source, expected in examples.items():
        assert normalize(source) == expected
        assert text_normalize(source) == expected


def test_malayalam_preserves_currency_attached_and_invalid_scientific_percents():
    normalize = MalayalamDigitsToWordsNumberNormalizer()
    for source in (
        "INR 5e3%",
        "5e3% AED",
        "1e+%",
        "01e3%",
        "1e3%%",
    ):
        assert normalize(source) == source
