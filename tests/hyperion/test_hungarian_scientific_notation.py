"""Tests for source-attested Hungarian scientific-notation readings."""

from hyperion.text_norm.hungarian_number_normalizer import (
    HungarianDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.hungarian_text_normalizer import HungarianTextNormalizer


def test_hungarian_scientific_notation_uses_normalalak_reading() -> None:
    """Validate positive and signed exponent examples from Hungarian materials."""
    normalize = HungarianDigitsToWordsNumberNormalizer()
    cases = {
        "6,7e7": "hat egész hét tizedszer tíz a hetediken",
        "9,8×10^-11": "kilenc egész nyolc tizedszer tíz a mínusz tizenegyediken",
        "4×10^-7": "négyszer tíz a mínusz hetediken",
        "−3,098e1": "mínusz három egész kilencvennyolc ezredszer tíz az elsőn",
        "2e+4": "kétszer tíz a plusz negyediken",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source
    normalize_text = HungarianTextNormalizer()
    assert normalize_text("6,7e7") == cases["6,7e7"]
    assert normalize_text("9,8×10^-11") == cases["9,8×10^-11"]


def test_hungarian_scientific_notation_preserves_unsupported_literals() -> None:
    """Keep ambiguous, malformed, and out-of-profile expressions unchanged."""
    normalize = HungarianDigitsToWordsNumberNormalizer()
    for source in (
        "12e3",  # Non-normalized mantissa.
        "0,5e2",  # Coefficient below one.
        "1.2e3",  # Hungarian scientific mantissas use decimal comma.
        "2,5e100",  # The ordinal renderer is independently covered only to 99.
        "2e+",  # Missing exponent.
        "HUF 1e3",  # Currency-attached scientific notation is not implemented.
        "2e3%",  # Percent-attached scientific notation is not implemented.
    ):
        assert normalize(source) == source
