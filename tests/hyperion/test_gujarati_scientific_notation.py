"""Regression tests for Gujarati scientific notation rendering."""

from hyperion.text_norm.gujarati_number_normalizer import (
    GujaratiDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.gujarati_text_normalizer import GujaratiTextNormalizer


def test_gujarati_scientific_notation_uses_multiplication_and_power_words() -> None:
    """Render the coefficient and exponent without evaluating the power."""
    normalize = GujaratiDigitsToWordsNumberNormalizer()

    assert normalize("2.5e3") == "બે દશાંશચિહ્ન પાંચ ગુણ્યા દસની ઘાત ત્રણ"
    assert normalize("2.5 × 10^3") == "બે દશાંશચિહ્ન પાંચ ગુણ્યા દસની ઘાત ત્રણ"
    assert normalize("2.5e-3") == ("બે દશાંશચિહ્ન પાંચ ગુણ્યા દસની ઘાત ઋણ ત્રણ")
    assert normalize("-2.5E+3") == ("ઋણ બે દશાંશચિહ્ન પાંચ ગુણ્યા દસની ઘાત ધન ત્રણ")


def test_gujarati_scientific_notation_accepts_native_digits() -> None:
    """Normalize Gujarati digits using the same canonical reading."""
    normalize = GujaratiDigitsToWordsNumberNormalizer()
    assert normalize("૨.૫e૩") == normalize("2.5e3")


def test_gujarati_scientific_notation_preserves_unsupported_expressions() -> None:
    """Do not partially expand non-normalized or malformed expressions."""
    normalize = GujaratiDigitsToWordsNumberNormalizer()
    for text in ("12e3", "0.5e3", "1e3.5", "3e", "1e1000000000000"):
        assert normalize(text) == text


def test_gujarati_text_normalizer_preserves_scientific_output() -> None:
    """Keep the rendered Gujarati scientific phrase through text cleanup."""
    normalize = GujaratiTextNormalizer()
    assert normalize("2.5e-3") == ("બે દશાંશચિહ્ન પાંચ ગુણ્યા દસની ઘાત ઋણ ત્રણ")
