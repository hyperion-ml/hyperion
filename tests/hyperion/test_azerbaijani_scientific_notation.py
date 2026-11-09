"""Azerbaijani readings for sourced standard-form scientific notation."""

from hyperion.text_norm.azerbaijani_number_normalizer import (
    AzerbaijaniDigitsToWordsNumberNormalizer,
)


def test_azerbaijani_scientific_notation_uses_comma_decimal_and_signed_power() -> None:
    """Render standard forms documented in Azerbaijan's grade 8 text."""
    normalize = AzerbaijaniDigitsToWordsNumberNormalizer()
    cases = {
        "4,35 × 10^6": "dörd tam yüzdə otuz beş vurulsun on üstü altı",
        "2,8e−7": "iki tam onda səkkiz vurulsun on üstü mənfi yeddi",
        "−1,05*10**+2": ("mənfi bir tam yüzdə sıfır beş vurulsun on üstü müsbət iki"),
    }
    for source, expected in cases.items():
        assert normalize(source) == expected


def test_azerbaijani_scientific_notation_preserves_unsupported_forms() -> None:
    """Do not partially convert nonstandard or unsupported expressions."""
    normalize = AzerbaijaniDigitsToWordsNumberNormalizer()
    for source in (
        "10e3",  # Standard form requires a coefficient below ten.
        "0,5e3",  # Standard form requires a coefficient of at least one.
        "01,2e3",  # Preserve a coefficient written with a leading zero.
        "3.5e2",  # Azerbaijani uses comma as the decimal mark.
        "3,5e2 AZN",  # Currency-attached scientific forms are unsupported.
        "3,5e+",  # Malformed exponent.
    ):
        assert normalize(source) == source
