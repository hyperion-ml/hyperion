"""Czech decimal, sign, percent, and koruna conversion regressions."""

from hyperion.text_norm.czech_number_normalizer import (
    CzechDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.czech_text_normalizer import CzechTextNormalizer


def test_czech_decimals_follow_sourced_decimal_comma_readings():
    normalize = CzechDigitsToWordsNumberNormalizer()
    examples = {
        "0,1": "nula celá jedna desetina",
        "2,3": "dvě celé tři desetiny",
        "2,05": "dvě celé pět setin",
        "1,0": "jedna celá nula desetin",
        "3,1415": "tři celé jedna čtyři jedna pět",
        "−2,5": "minus dvě celé pět desetin",
        "+21": "plus dvacet jedna",
        "1 024,007": "tisíc dvacet čtyři celé sedm tisícin",
    }
    for numeric, words in examples.items():
        assert normalize(numeric) == words


def test_czech_percentages_use_czech_counted_noun_forms():
    normalize = CzechDigitsToWordsNumberNormalizer()
    examples = {
        "1%": "jedno procento",
        "2 %": "dvě procenta",
        "5%": "pět procent",
        "4,2%": "čtyři celé dvě desetiny procenta",
    }
    for numeric, words in examples.items():
        assert normalize(numeric) == words


def test_czech_czk_amounts_use_koruna_and_haler_forms():
    normalize = CzechDigitsToWordsNumberNormalizer()
    examples = {
        "1 Kč": "jedna koruna",
        "2 Kč": "dvě koruny",
        "5 CZK": "pět korun",
        "2,50 Kč": "dvě koruny padesát haléřů",
        "0,01 Kč": "nula korun jedna haléř",
        "−3,04 Kč": "minus tři koruny čtyři haléře",
        "9 999,99 Kč": (
            "devět tisíc devět set devadesát devět korun " "devadesát devět haléřů"
        ),
    }
    for numeric, words in examples.items():
        assert normalize(numeric) == words


def test_czech_unsupported_or_ambiguous_numeric_syntax_stays_intact():
    normalize = CzechDigitsToWordsNumberNormalizer()
    examples = (
        "1.23",
        "01,5",
        "1,234 Kč",
        "2025-10-31",
        "12:30",
    )
    for text in examples:
        assert normalize(text) == text
    assert normalize("1e3") == "jedna krát deset na exponent tři"


def test_czech_text_pipeline_converts_supported_amounts_before_cleanup():
    normalize = CzechTextNormalizer()
    assert normalize("Cena je 12,50 Kč.") == ("cena je dvanáct korun padesát haléřů")
    assert normalize("Sleva činí 2,3 %.") == (
        "sleva činí dvě celé tři desetiny procenta"
    )
    assert normalize("Hodnota je 2,05.") == ("hodnota je dvě celé pět setin")
