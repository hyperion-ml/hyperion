"""Regression tests for explicit Surinamese dollar normalization in Dutch."""

from hyperion.text_norm.dutch_number_normalizer import (
    DutchDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.dutch_text_normalizer import DutchTextNormalizer


def test_dutch_digits_to_words_supports_explicit_regional_currency_amounts() -> None:
    """Render explicit Dutch currency forms without losing currency identity."""
    normalize = DutchDigitsToWordsNumberNormalizer()
    cases = {
        "SRD 1": "een Surinaamse dollar",
        "SRD 12,50": "twaalf Surinaamse dollar en vijftig cent",
        "1,20 SRD": "een Surinaamse dollar en twintig cent",
        "SRD 0,05": "nul Surinaamse dollar en vijf cent",
        "−SRD 0,05": "min nul Surinaamse dollar en vijf cent",
        "−SRD 2,50": "min twee Surinaamse dollar en vijftig cent",
        "SRD 0,00": "nul Surinaamse dollar",
        "EUR 0,05": "nul euro en vijf cent",
        "−EUR 0,05": "min nul euro en vijf cent",
        "SRD 1.234,56": (
            "duizendtweehonderdvierendertig Surinaamse dollar en " "zesenvijftig cent"
        ),
        "SRD 1,234": "SRD 1,234",
        "+SRD 1": "plus een Surinaamse dollar",
        "SRD 1e3": "SRD 1e3",
        "$12": "$12",
        "USD 12": "twaalf Amerikaanse dollars",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source


def test_dutch_text_normalizer_preserves_supported_srd_amounts() -> None:
    """Ensure the text pipeline passes explicit SRD amounts through intact."""
    normalize = DutchTextNormalizer()
    assert normalize("Prijs: SRD 12,50") == (
        "prijs twaalf Surinaamse dollar en vijftig cent"
    )
