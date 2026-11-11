"""Regression tests for explicitly coded Portuguese regional currencies.

CLDR Portuguese names XAF ``franco CFA de BEAC`` and its plural ``francos
CFA de BEAC``. The International Civil Aviation Organization lists Portuguese
as an official language of Equatorial Guinea and XAF as its official currency:
https://unicode.org/cldr/charts/49/summary/pt.html
https://www.icao.int/events/ican2026/country-information
"""

from hyperion.text_norm.portuguese_number_normalizer import (
    PortugueseDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.portuguese_text_normalizer import PortugueseTextNormalizer


def test_portuguese_regional_currencies_use_locale_names_and_agreement():
    normalize = PortugueseDigitsToWordsNumberNormalizer()
    examples = {
        "AOA 1": "um kwanza angolano",
        "2 CVE": "dois escudos cabo-verdianos",
        "CVE 1,50": "um escudo cabo-verdiano e cinquenta centavos",
        "MOP 1": "uma pataca macaense",
        "MOP 2": "duas patacas macaenses",
        "MOP 21": "vinte e uma patacas macaenses",
        "AOA 1,50": "um kwanza angolano e cinquenta cêntimos",
        "MZN 2": "dois meticais moçambicanos",
        "−STN 1": "menos uma dobra de são tomé e príncipe",
        "STN 2": "duas dobras de são tomé e príncipe",
        "USD 1": "um dólar dos estados unidos",
        "INR 1": "uma rupia indiana",
        "2 INR": "duas rupias indianas",
        "INR 1,01": "uma rupia indiana e uma paisa",
        "INR 2,50": "duas rupias indianas e cinquenta paisas",
        "1,21 INR": "uma rupia indiana e vinte e uma paisas",
        "−INR 3": "menos três rupias indianas",
        "−INR 0,01": "menos zero rupias indianas e uma paisa",
        "CHF 1": "um franco suíço",
        "2 CHF": "dois francos suíços",
        "XOF 2": "dois francos cfa de bceao",
        "XAF 1": "um franco cfa de beac",
        "2 XAF": "dois francos cfa de beac",
        "−XAF 3": "menos três francos cfa de beac",
        "AOA 1.234": "mil e duzentos e trinta e quatro kwanzas angolanos",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source
    assert PortugueseTextNormalizer()("MZN 4,50") == (
        "quatro meticais moçambicanos e cinquenta centavos"
    )
    assert PortugueseTextNormalizer()("XAF 2") == "dois francos cfa de beac"
    assert PortugueseTextNormalizer()("MOP 2,50") == (
        "duas patacas macaenses e cinquenta avos"
    )
    assert PortugueseTextNormalizer()("AOA 1,50") == (
        "um kwanza angolano e cinquenta cêntimos"
    )
    assert PortugueseTextNormalizer()("CHF 1,50") == (
        "um franco suíço e cinquenta cêntimos"
    )
    assert PortugueseTextNormalizer()("CVE 1,50") == (
        "um escudo cabo verdiano e cinquenta centavos"
    )


def test_portuguese_regional_currency_preserves_unsupported_amounts():
    normalize = PortugueseDigitsToWordsNumberNormalizer()
    for source in (
        "AOA 01",
        "$12",
        "₹1",  # Require an explicit code; Portuguese is used across regions.
        "CHF 1,234",  # CHF supports two validated cêntimo digits only.
        "XAF 1,50",  # No Portuguese XAF minor-unit reading is validated.
        "EUR 1+2",
        "1+2 EUR",
        "BRL 1 - 2",
        "1+2 MOP",
        "1 milhão EUR + 2",
    ):
        assert normalize(source) == source

    assert PortugueseTextNormalizer()("Custo: MOP 1.") == ("custo uma pataca macaense")


def test_portuguese_regional_currency_amounts_include_minor_units():
    normalize = PortugueseDigitsToWordsNumberNormalizer()
    examples = {
        "AOA 1,50": "um kwanza angolano e cinquenta cêntimos",
        "1,01 AOA": "um kwanza angolano e um cêntimo",
        "AOA 0,00": "zero kwanzas angolanos",
        "−AOA 0,50": "menos zero kwanzas angolanos e cinquenta cêntimos",
        "AOA 41.866,71": (
            "quarenta e um mil e oitocentos e sessenta e seis kwanzas angolanos "
            "e setenta e um cêntimos"
        ),
        "CVE 5 040 335,26": (
            "cinco milhões e quarenta mil e trezentos e trinta e cinco "
            "escudos cabo-verdianos e vinte e seis centavos"
        ),
        "−CVE 0,50": "menos zero escudos cabo-verdianos e cinquenta centavos",
        "MZN 4,50": "quatro meticais moçambicanos e cinquenta centavos",
        "STN 1,01": "uma dobra de são tomé e príncipe e um cêntimo",
        "−STN 2,50": ("menos duas dobras de são tomé e príncipe e cinquenta cêntimos"),
        "1,01 MZN": "um metical moçambicano e um centavo",
        "−MZN 0,50": "menos zero meticais moçambicanos e cinquenta centavos",
        "MZN 1.234,50": "mil e duzentos e trinta e quatro meticais moçambicanos e cinquenta centavos",
        "CHF 1,01": "um franco suíço e um cêntimo",
        "CHF 2,50": "dois francos suíços e cinquenta cêntimos",
        "−CHF 0,05": "menos zero francos suíços e cinco cêntimos",
        "CHF 0,00": "zero francos suíços",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source


def test_portuguese_brazilian_real_scaled_million_amounts():
    normalize = PortugueseDigitsToWordsNumberNormalizer(dialect="pt-BR")
    examples = {
        "R$ 1 milhão": "um milhão de reais",
        "R$ 0,5 milhão": "quinhentos mil reais",
        "R$ 1,5 milhão": "um milhão e quinhentos mil reais",
        "R$ +1 milhão": "mais um milhão de reais",
        "BRL 2,5 milhões": "dois milhões e quinhentos mil reais",
        "−R$ 2,5 milhões": "menos dois milhões e quinhentos mil reais",
        "1,5 milhão de BRL": "um milhão e quinhentos mil reais",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source
    assert PortugueseTextNormalizer(dialect="pt-BR")("Custo: R$ 1,5 milhão.") == (
        "custo um milhão e quinhentos mil reais"
    )


def test_portuguese_brazilian_real_scaled_amounts_preserve_invalid_forms():
    normalize = PortugueseDigitsToWordsNumberNormalizer(dialect="pt-BR")
    for source in (
        "R$ 01 milhão",
        "R$ 2 milhão",
        "R$ 1,5 milhões",
        "R$ 1000000 milhões",
        "R$ 1,2345 milhão",
    ):
        assert normalize(source) == source


def test_portuguese_regional_currency_preserves_unsupported_precision():
    normalize = PortugueseDigitsToWordsNumberNormalizer()
    for source in (
        "AOA 1,234",
        "AOA 01,50",
        "CVE 1,234",
        "CVE 01,50",
        "MZN 1,234",
        "MZN 01,50",
        "MOP 1,234",
        "MOP 01,50",
        "STN 1,234",
        "STN 01,50",
        "INR 1,234",
        "INR 01,50",
    ):
        assert normalize(source) == source

    positive_amounts = {
        "AOA +1,50": "mais um kwanza angolano e cinquenta cêntimos",
        "CVE +1,50": "mais um escudo cabo-verdiano e cinquenta centavos",
        "MZN +1,50": "mais um metical moçambicano e cinquenta centavos",
        "MOP +1,50": "mais uma pataca macaense e cinquenta avos",
        "STN +1,50": ("mais uma dobra de são tomé e príncipe e cinquenta cêntimos"),
    }
    for source, expected in positive_amounts.items():
        assert normalize(source) == expected

    assert PortugueseTextNormalizer()("Valor: INR 1,01.") == (
        "valor uma rupia indiana e uma paisa"
    )


def test_portuguese_macanese_pataca_amounts_include_avos():
    normalize = PortugueseDigitsToWordsNumberNormalizer()
    examples = {
        "MOP 2,50": "duas patacas macaenses e cinquenta avos",
        "1,01 MOP": "uma pataca macaense e um avo",
        "MOP 763,64": (
            "setecentas e sessenta e três patacas macaenses e sessenta e quatro avos"
        ),
        "−MOP 0,50": "menos zero patacas macaenses e cinquenta avos",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source
