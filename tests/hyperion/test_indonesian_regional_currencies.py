"""Regression tests for Indonesian names of regional currencies."""

from hyperion.text_norm.indonesian_number_normalizer import (
    IndonesianDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.indonesian_text_normalizer import IndonesianTextNormalizer


def test_indonesian_regional_currency_names_and_minor_units():
    normalize = IndonesianDigitsToWordsNumberNormalizer()
    assert normalize("MYR 1") == "satu ringgit Malaysia"
    assert normalize("1,50 MYR") == "satu ringgit Malaysia lima puluh sen"
    assert normalize("BND 0,05") == "nol dolar Brunei lima sen"
    assert normalize("SGD 2,01") == "dua dolar Singapura satu sen"
    assert normalize("−SGD 3,50") == ("negatif tiga dolar Singapura lima puluh sen")
    assert normalize("+BND 2") == "positif dua dolar Brunei"
    assert normalize("AED 1,50") == ("satu dirham Uni Emirat Arab lima puluh fils")
    assert normalize("SAR 1,01") == "satu riyal Arab Saudi satu halalah"
    assert normalize("−SAR 0,05") == ("negatif nol riyal Arab Saudi lima halalah")
    assert normalize("+AED 2") == "positif dua dirham Uni Emirat Arab"
    assert normalize("QAR 1,25") == "satu rial Qatar dua puluh lima dirham"
    assert normalize("−QAR 0,50") == "negatif nol rial Qatar lima puluh dirham"


def test_indonesian_explicit_usd_uses_dolar_as_and_sen():
    normalize = IndonesianDigitsToWordsNumberNormalizer()
    examples = {
        "USD 1": "satu dolar AS",
        "US$ 2": "dua dolar AS",
        "USD 1,50": "satu dolar AS lima puluh sen",
        "US$ 0,01": "nol dolar AS satu sen",
        "−USD 2,05": "negatif dua dolar AS lima sen",
        "+US$ 5": "positif lima dolar AS",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source
    assert normalize("$5") == "$5"
    for unsupported in ("USD 01,50", "USD 1,234", "US$ 1.50"):
        assert normalize(unsupported) == unsupported
    assert IndonesianTextNormalizer()("Biaya US$ 1,50.") == (
        "biaya satu dolar AS lima puluh sen"
    )


def test_indonesian_omr_uses_three_fractional_digits_for_baisa():
    normalize = IndonesianDigitsToWordsNumberNormalizer()
    examples = {
        "OMR 1": "satu rial Oman",
        "OMR 1,5": "satu rial Oman lima ratus baisa",
        "OMR 0,001": "nol rial Oman satu baisa",
        "OMR 1,250": "satu rial Oman dua ratus lima puluh baisa",
        "−OMR 0,005": "negatif nol rial Oman lima baisa",
        "+OMR 2,000": "positif dua rial Oman",
        "OMR 1.234,567": (
            "seribu dua ratus tiga puluh empat rial Oman "
            "lima ratus enam puluh tujuh baisa"
        ),
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    for source in ("OMR 01,500", "OMR 1,2345", "OMR 1,23.456"):
        assert normalize(source) == source

    assert IndonesianTextNormalizer()("Upah OMR 1,5.") == (
        "upah satu rial Oman lima ratus baisa"
    )


def test_indonesian_regional_currencies_require_explicit_codes():
    normalize = IndonesianDigitsToWordsNumberNormalizer()
    for text in (
        "$5",
        "MYR 12.34",
        "BND 1,234",
        "SGD 01,50",
        "MYR 1,234.50",
        "SAR 1.50",
        "AED 01,50",
        "QAR 1.50",
    ):
        assert normalize(text) == text


def test_indonesian_regional_currencies_work_in_text_normalizer():
    normalize = IndonesianTextNormalizer()
    assert normalize("Harga SGD 1,50.") == ("harga satu dolar Singapura lima puluh sen")
    assert normalize("Biaya SAR 0,05.") == ("biaya nol riyal Arab Saudi lima halalah")
