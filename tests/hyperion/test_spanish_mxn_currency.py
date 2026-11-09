"""Regression tests for explicit Mexican-peso expansion in Spanish."""

from hyperion.text_norm.spanish_number_normalizer import (
    SpanishDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.spanish_text_normalizer import SpanishTextNormalizer


def test_spanish_mxn_currency_amounts():
    normalize = SpanishDigitsToWordsNumberNormalizer()
    examples = {
        "MXN 1": "un peso mexicano",
        "MXN 21": "veintiún pesos mexicanos",
        "MXN 45.45": "cuarenta y cinco pesos mexicanos con cuarenta y cinco centavos",
        "MXN 1,250.50": (
            "mil doscientos cincuenta pesos mexicanos con cincuenta centavos"
        ),
        "1,250.50 MXN": (
            "mil doscientos cincuenta pesos mexicanos con cincuenta centavos"
        ),
        "−MXN 12.05": "menos doce pesos mexicanos con cinco centavos",
        "MXN 0.50": "cincuenta centavos de peso mexicano",
        "MXN 0.00": "cero pesos mexicanos",
        "MXN 1,000,000.00": "un millón de pesos mexicanos",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source


def test_spanish_mxn_preserves_ambiguous_or_unsupported_currency_forms():
    normalize = SpanishDigitsToWordsNumberNormalizer()
    for source in (
        "$12.50",
        "MXN 1.234",
        "MXN 1.2345",
        "MXN 01.50",
        "MXN 1,25,000.00",
    ):
        assert normalize(source) == source

    assert SpanishTextNormalizer()("Costó MXN 45.45.") == (
        "costó cuarenta y cinco pesos mexicanos con cuarenta y cinco centavos"
    )


def test_spanish_explicit_regional_currency_codes():
    normalize = SpanishDigitsToWordsNumberNormalizer()
    examples = {
        "ARS 1": "un peso argentino",
        "BOB 1.50": "un boliviano con cincuenta centavos",
        "2 BOB": "dos bolivianos",
        "−BOB 0.01": "menos un centavo de boliviano",
        "BRL 1,50": "un real brasileño con cincuenta centavos",
        "BRL 0.01": "un centavo de real brasileño",
        "−BRL 12,05": "menos doce reales brasileños con cinco centavos",
        "BZD 1.50": "un dólar beliceño con cincuenta centavos",
        "BZD 0.01": "un centavo de dólar beliceño",
        "−BZD 12,05": "menos doce dólares beliceños con cinco centavos",
        "HNL 1.50": "un lempira hondureño con cincuenta centavos",
        "HNL 0.01": "un centavo de lempira hondureño",
        "−NIO 12,05": "menos doce córdobas nicaragüenses con cinco centavos",
        "NIO 0.00": "cero córdobas nicaragüenses",
        "COP 1.50": "un peso colombiano con cincuenta centavos",
        "COP 0.01": "un centavo de peso colombiano",
        "−COP 12,05": "menos doce pesos colombianos con cinco centavos",
        "CRC 1.50": "un colón costarricense con cincuenta céntimos",
        "CRC 0.01": "un céntimo de colón costarricense",
        "−CRC 12,05": "menos doce colones costarricenses con cinco céntimos",
        "CUP 1.50": "un peso cubano con cincuenta centavos",
        "CUP 0.01": "un centavo de peso cubano",
        "−CUP 12,05": "menos doce pesos cubanos con cinco centavos",
        "VES 1.50": "un bolívar venezolano con cincuenta céntimos",
        "VES 0.01": "un céntimo de bolívar venezolano",
        "−VES 12,05": "menos doce bolívares venezolanos con cinco céntimos",
        "UYU 1.50": "un peso uruguayo con cincuenta centésimos",
        "UYU 0.01": "un centésimo de peso uruguayo",
        "−UYU 12,05": "menos doce pesos uruguayos con cinco centésimos",
        "PAB 1.50": "un balboa panameño con cincuenta centésimos",
        "PAB 0.01": "un centésimo de balboa panameño",
        "−PAB 12,05": "menos doce balboas panameños con cinco centésimos",
        "B/. 1": "un balboa panameño",
        "B/.1.50": "un balboa panameño con cincuenta centésimos",
        "−B/. 0.01": "menos un centésimo de balboa panameño",
        "1.50 B/.": "un balboa panameño con cincuenta centésimos",
        "₡1": "un colón costarricense",
        "₡1.50": "un colón costarricense con cincuenta céntimos",
        "−₡0.01": "menos un céntimo de colón costarricense",
        "1.50 ₡": "un colón costarricense con cincuenta céntimos",
        "2 CLP": "dos pesos chilenos",
        "−COP 21": "menos veintiún pesos colombianos",
        "CRC 1250": "mil doscientos cincuenta colones costarricenses",
        "GTQ 1": "un quetzal guatemalteco",
        "NIO 2": "dos córdobas nicaragüenses",
        "PEN 1": "un sol peruano",
        "PEN 1.50": "un sol peruano con cincuenta céntimos",
        "−PEN 0.01": "menos un céntimo de sol peruano",
        "PEN 1,250.05": "mil doscientos cincuenta soles peruanos con cinco céntimos",
        "PHP 1.50": "un peso filipino con cincuenta centavos",
        "PhP 0.25": "veinticinco centavos de peso filipino",
        "₱1,250.50": "mil doscientos cincuenta pesos filipinos con cincuenta centavos",
        "−₱0.01": "menos un centavo de peso filipino",
        "PHP 0.01": "un centavo de peso filipino",
        "−PHP 12,05": "menos doce pesos filipinos con cinco centavos",
        "PHP 0.00": "cero pesos filipinos",
        "S/ 2.10": "dos soles peruanos con diez céntimos",
        "S/ −0.05": "menos cinco céntimos de sol peruano",
        "PYG 2": "dos guaraníes paraguayos",
        "USD 1": "un dólar estadounidense",
        "XAF 1": "un franco CFA de África Central",
        "VES 21": "veintiún bolívares venezolanos",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    for source in (
        "B/. 1.234",
        "B/. 01.50",
        "₡1.234",
        "₡01.50",
    ):
        assert normalize(source) == source

    assert normalize("+B/. 1.00") == "más un balboa panameño"
    assert normalize("B/. +1.00") == "más un balboa panameño"
    assert normalize("+₡1.00") == "más un colón costarricense"

    assert SpanishTextNormalizer()("Cuesta B/. 1.50.") == (
        "cuesta un balboa panameño con cincuenta centésimos"
    )
    assert SpanishTextNormalizer()("Cuesta ₡1,50.") == (
        "cuesta un colón costarricense con cincuenta céntimos"
    )


def test_spanish_regional_currency_preservation_and_text_pipeline():
    normalize = SpanishDigitsToWordsNumberNormalizer()
    for source in (
        "$12",
        "PEN 1.234",
        "PEN 1.005",
        "S/ 1.234",
        "ARS 01",
        "ARS 1,25,000",
        "BOB 1,234",
        "BOB 1.005",
        "BOB 01.50",
        "BZD 1.234",
        "BZD 1,234",
        "BRL 1,234",
        "BRL 1.234,50",
        "COP 1.234",
        "COP 1,234",
        "HNL 1.234",
        "HNL 1,234",
        "NIO 01.50",
        "UYU 1.234",
        "UYU 1,234",
        "CRC 1,234",
        "CRC 1.234",
        "CUP 1,234",
        "CUP 1.005",
        "PHP 1.234",
        "PHP 1,234",
        "PAB 1,234",
        "VES 1.234",
        "ARS 1,000,000,000,000",
    ):
        assert normalize(source) == source

    assert SpanishTextNormalizer()("Costó COP 1250.") == (
        "costó mil doscientos cincuenta pesos colombianos"
    )
    assert SpanishTextNormalizer()("Costó S/ 2.10.") == (
        "costó dos soles peruanos con diez céntimos"
    )
    assert SpanishTextNormalizer()("ARS 1.50") == (
        "un peso argentino con cincuenta centavos"
    )
    assert SpanishTextNormalizer()("El costo es BOB 1.50.") == (
        "el costo es un boliviano con cincuenta centavos"
    )
    assert SpanishDigitsToWordsNumberNormalizer(dialect="spa-blz")("$1.50") == (
        "un dólar beliceño con cincuenta centavos"
    )
    assert SpanishTextNormalizer(dialect="spa-blz")("Cuesta $1.50.") == (
        "cuesta un dólar beliceño con cincuenta centavos"
    )
    assert SpanishTextNormalizer(dialect="spa-col")("Cuesta $1.50.") == (
        "cuesta un peso colombiano con cincuenta centavos"
    )
    assert normalize("USD 12.50") == (
        "doce dólares estadounidenses con cincuenta centavos"
    )
    assert normalize("USD 1.50") == ("un dólar estadounidense con cincuenta centavos")
    assert normalize("ARS 1.50") == ("un peso argentino con cincuenta centavos")
    assert normalize("ARS 1,25") == ("un peso argentino con veinticinco centavos")


def test_spanish_dominican_peso_decimal_amounts():
    normalize = SpanishDigitsToWordsNumberNormalizer()
    examples = {
        "DOP 1.01": "un peso dominicano con un centavo",
        "1.50 DOP": "un peso dominicano con cincuenta centavos",
        "−DOP 0.05": "menos cinco centavos de peso dominicano",
        "DOP 1,250.05": (
            "mil doscientos cincuenta pesos dominicanos con cinco centavos"
        ),
        "DOP 1,25": "un peso dominicano con veinticinco centavos",
        "DOP 0.00": "cero pesos dominicanos",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    for source in ("DOP 1,234", "DOP 1.234", "DOP 1.005", "DOP 01.50"):
        assert normalize(source) == source

    assert SpanishTextNormalizer()("El precio es DOP 12.50.") == (
        "el precio es doce pesos dominicanos con cincuenta centavos"
    )


def test_spanish_guatemalan_quetzal_decimal_amounts():
    normalize = SpanishDigitsToWordsNumberNormalizer()
    examples = {
        "GTQ 1": "un quetzal guatemalteco",
        "GTQ 1.50": "un quetzal guatemalteco con cincuenta centavos",
        "2 GTQ": "dos quetzales guatemaltecos",
        "GTQ 10,25": "diez quetzales guatemaltecos con veinticinco centavos",
        "−GTQ 0.01": "menos un centavo de quetzal guatemalteco",
        "GTQ 0.00": "cero quetzales guatemaltecos",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    for source in ("GTQ 1,234", "GTQ 1.234", "GTQ 1.005", "GTQ 01.50"):
        assert normalize(source) == source

    assert SpanishTextNormalizer()("Cuesta GTQ 55.75.") == (
        "cuesta cincuenta y cinco quetzales guatemaltecos con setenta y cinco centavos"
    )


def test_spanish_guatemala_locale_resolves_the_official_quetzal_symbol():
    normalize = SpanishDigitsToWordsNumberNormalizer(dialect="spa-gtm")
    assert normalize("Q 1.50") == ("un quetzal guatemalteco con cincuenta centavos")
    assert normalize("−Q 0.01") == "menos un centavo de quetzal guatemalteco"
    assert normalize("Q 1,234") == "Q 1,234"
    assert SpanishDigitsToWordsNumberNormalizer()("Q 1.50") == "Q 1.50"
    assert SpanishTextNormalizer(dialect="spa-gtm")("Cuesta Q55.75.") == (
        "cuesta cincuenta y cinco quetzales guatemaltecos con setenta y cinco centavos"
    )
