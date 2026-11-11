"""Explicit examples for English large numbers, science, and currency forms."""

import pytest

from hyperion.text_norm import EnglishTextNormalizer
from hyperion.text_norm.english_number_normalizers import (
    EnglishWordToDigitsNumberNormalizer,
    EnglishDigitsToWordsNumberNormalizer,
)


@pytest.mark.parametrize(
    "numeral, spoken",
    [
        ("1001", "one thousand one"),
        ("1100", "one thousand one hundred"),
        ("100000", "one hundred thousand"),
        ("1000000", "one million"),
        ("1001000", "one million one thousand"),
        ("1000100", "one million one hundred"),
        ("1000000000", "one billion"),
        (
            "1234567890",
            "one billion two hundred thirty four million five hundred sixty seven thousand eight hundred ninety",
        ),
        (
            "999999999999",
            "nine hundred ninety nine billion nine hundred ninety nine million nine hundred ninety nine thousand nine hundred ninety nine",
        ),
        ("1000000th", "one millionth"),
        ("1000000001st", "one billion first"),
        (
            "-1234567.05",
            "minus one million two hundred thirty four thousand five hundred sixty seven point zero five",
        ),
    ],
)
def test_large_cardinals_and_ordinals(numeral, spoken):
    assert EnglishDigitsToWordsNumberNormalizer()(numeral) == spoken
    assert EnglishWordToDigitsNumberNormalizer()(spoken) == numeral
    assert EnglishTextNormalizer()(numeral) == spoken


@pytest.mark.parametrize(
    "numeral, spoken, canonical",
    [
        ("1.2e-6", "one point two times ten to the power of minus six", "1.2e-6"),
        ("-1.2E+6", "minus one point two times ten to the power of plus six", "-1.2e6"),
        ("1.2 × 10^-6", "one point two times ten to the power of minus six", "1.2e-6"),
        ("1.2 x 10^-6", "one point two times ten to the power of minus six", "1.2e-6"),
        ("1.2*10**-6", "one point two times ten to the power of minus six", "1.2e-6"),
        (
            "0.0010e0",
            "zero point zero zero one zero times ten to the power of zero",
            "0.0010e0",
        ),
        ("USD1.2e6", "one point two times ten to the power of six dollars", "$1.2e6"),
        (
            "-CHF1.2e6",
            "minus one point two times ten to the power of six swiss francs",
            "-CHF1.2e6",
        ),
        (
            "1.2e-6%",
            "one point two times ten to the power of minus six percent",
            "1.2e-6%",
        ),
    ],
)
def test_scientific_notation(numeral, spoken, canonical):
    assert EnglishDigitsToWordsNumberNormalizer()(numeral) == spoken
    assert EnglishWordToDigitsNumberNormalizer()(numeral) == canonical
    assert EnglishWordToDigitsNumberNormalizer()(spoken) == canonical
    assert EnglishTextNormalizer()(numeral + ".") == spoken
    forward = EnglishTextNormalizer(
        standardize_numbers_words_to_digits=True, standardize_numbers_digits_to_words=False
    )
    assert forward(spoken + ".") == canonical


@pytest.mark.parametrize(
    "spoken, canonical",
    [
        ("three times ten to the fifth", "3e5"),
        ("three multiplied by ten to the power of five", "3e5"),
        ("one pound and twenty five pence", "£1.25"),
        ("minus one pound and twenty five pence", "-£1.25"),
        ("one penny", "£0.01"),
        ("minus one penny", "-£0.01"),
        (
            "I paid ten canadian dollars and twelve swiss francs.",
            "I paid CAD10 and CHF12.",
        ),
    ],
)
def test_additional_spoken_forms(spoken, canonical):
    assert EnglishWordToDigitsNumberNormalizer()(spoken) == canonical


@pytest.mark.parametrize(
    "numeral, spoken, canonical",
    [
        ("JPY100", "one hundred yen", "¥100"),
        ("CNY12", "twelve yuan", "CNY12"),
        ("INR12.5", "twelve point five rupees", "₹12.5"),
        ("KRW12", "twelve won", "₩12"),
        ("RUB12", "twelve rubles", "₽12"),
        ("TRY12", "twelve turkish lira", "₺12"),
        ("CHF12.5", "twelve point five swiss francs", "CHF12.5"),
        ("CAD12.50", "twelve canadian dollars and fifty cents", "CAD12.50"),
        ("AUD12", "twelve australian dollars", "AUD12"),
        ("NZD12", "twelve new zealand dollars", "NZD12"),
        ("SGD12", "twelve singapore dollars", "SGD12"),
        ("HKD12", "twelve hong kong dollars", "HKD12"),
        ("BRL12", "twelve brazilian reals", "BRL12"),
        ("MXN12", "twelve mexican pesos", "MXN12"),
        ("ZAR12", "twelve south african rand", "ZAR12"),
        ("NOK12", "twelve Norwegian kroner", "NOK12"),
        (
            "NOK12.50",
            "twelve Norwegian kroner and fifty øre",
            "NOK12.50",
        ),
        ("AED12", "twelve uae dirhams", "AED12"),
        ("SAR12", "twelve saudi riyals", "SAR12"),
        ("C$12.50", "twelve canadian dollars and fifty cents", "CAD12.50"),
        ("12 chf", "twelve swiss francs", "CHF12"),
        ("¥12", "twelve yen", "¥12"),
    ],
)
def test_currency_names_and_codes(numeral, spoken, canonical):
    assert EnglishDigitsToWordsNumberNormalizer()(numeral) == spoken
    assert EnglishWordToDigitsNumberNormalizer()(spoken) == canonical
    assert EnglishTextNormalizer()(numeral) == spoken


def test_norwegian_krone_names_and_minor_units():
    reverse = EnglishDigitsToWordsNumberNormalizer()
    forward = EnglishWordToDigitsNumberNormalizer()

    assert reverse("NOK1") == "one Norwegian krone"
    assert forward("one Norwegian krone") == "NOK1"
    assert reverse("NOK0.50") == "zero Norwegian kroner and fifty øre"
    assert forward("zero Norwegian kroner and fifty øre") == "NOK0.50"


@pytest.mark.parametrize(
    "numeral",
    [
        "1000000000000",
        "1000000000000th",
        "-1000000000000",
        "0012",
        "21th",
        "1e3.4",
        "1,200e6",
        "1.2.3e6",
        "1e-",
        "1.2 × 10^3.4",
    ],
)
def test_unsupported_forms_are_preserved(numeral):
    assert EnglishDigitsToWordsNumberNormalizer()(numeral) == numeral
    assert EnglishTextNormalizer()(numeral) == numeral
    if "e" in numeral or "×" in numeral:
        assert EnglishWordToDigitsNumberNormalizer()(numeral) == numeral
