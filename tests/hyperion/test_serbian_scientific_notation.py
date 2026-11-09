"""Regression tests for Serbian scientific-notation rendering."""

import pytest

from hyperion.text_norm.serbian_number_normalizer import (
    SerbianDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.serbian_text_normalizer import SerbianTextNormalizer


@pytest.mark.parametrize(
    "script, source, expected",
    [
        (
            "cyrillic",
            "1e3",
            "један пута десет на степен три",
        ),
        (
            "cyrillic",
            "1,25E-3",
            "један зарез два пет пута десет на степен минус три",
        ),
        (
            "cyrillic",
            "−2.5e+4",
            "минус два зарез пет пута десет на степен плус четири",
        ),
        (
            "latin",
            "1×10^3",
            "jedan puta deset na stepen tri",
        ),
        (
            "latin",
            "1.20e-03",
            "jedan zarez dva nula puta deset na stepen minus tri",
        ),
    ],
)
def test_serbian_scientific_notation(script, source, expected):
    normalizer = SerbianDigitsToWordsNumberNormalizer(script=script)
    assert normalizer(source) == expected


@pytest.mark.parametrize(
    "source",
    [
        "0e2",  # coefficient must be in normalized scientific form
        "10e3",  # normalized coefficient must be below ten
        "1e1000000000000",  # exponent exceeds the supported cardinal range
        "1e3%",  # percentage-attached scientific notation is not implemented
        "RSD 1e3",  # currency-attached scientific notation is not implemented
        "1e+",  # malformed exponent
    ],
)
def test_serbian_unsupported_scientific_notation_is_preserved(source):
    normalizer = SerbianDigitsToWordsNumberNormalizer()
    assert normalizer(source) == source


@pytest.mark.parametrize(
    "script, source, expected",
    [
        (
            "cyrillic",
            "RSD 1,50",
            "један динар и педесет пара",
        ),
        (
            "cyrillic",
            "BAM 1,05",
            "једна конвертибилна марка и пет фенинга",
        ),
        (
            "cyrillic",
            "BAM 2,50",
            "две конвертибилне марке и педесет фенинга",
        ),
        (
            "cyrillic",
            "BAM 5,01",
            "пет конвертибилних марака и један фенинг",
        ),
        (
            "cyrillic",
            "EUR 1,50",
            "један евро и педесет центи",
        ),
        (
            "cyrillic",
            "EUR 2,02",
            "два евра и два цента",
        ),
        (
            "cyrillic",
            "EUR 5,05",
            "пет евра и пет центи",
        ),
        (
            "latin",
            "€ 1,50",
            "jedan evro i pedeset centi",
        ),
        (
            "latin",
            "−BAM 0,50",
            "minus nula konvertibilnih maraka i pedeset feninga",
        ),
    ],
)
def test_serbian_currency_amounts(script, source, expected):
    normalizer = SerbianDigitsToWordsNumberNormalizer(script=script)
    assert normalizer(source) == expected


@pytest.mark.parametrize(
    "source",
    [
        "EUR 1,234",
        "BAM 01,50",
        "RSD 1,005",
        "EUR 1,50e3",
        "USD 1,50",
        "KM 1,50",
    ],
)
def test_serbian_unsupported_currency_amounts_are_preserved(source):
    normalizer = SerbianDigitsToWordsNumberNormalizer()
    assert normalizer(source) == source


@pytest.mark.parametrize("locale", ["srp-bih", "sr-BA"])
@pytest.mark.parametrize(
    "source, expected",
    [
        ("KM 1,05", "једна конвертибилна марка и пет фенинга"),
        ("2,50 KM", "две конвертибилне марке и педесет фенинга"),
    ],
)
def test_serbian_bosnia_locale_resolves_km_currency_symbol(locale, source, expected):
    normalizer = SerbianDigitsToWordsNumberNormalizer(currency_locale=locale)
    assert normalizer(source) == expected


def test_serbian_factory_passes_bosnia_locale_to_currency_normalizer():
    from hyperion.text_norm.text_normalizer_factory import TextNormalizerFactory

    assert TextNormalizerFactory.create("srp", dialect="srp-bih")("Cena: KM 1,05.") == (
        "cena једна конвертибилна марка и пет фенинга"
    )


def test_serbian_currency_amounts_survive_the_text_normalizer_pipeline():
    normalize = SerbianTextNormalizer(script="latin")
    assert normalize("Cena je BAM 1,50.") == (
        "cena je jedna konvertibilna marka i pedeset feninga"
    )
