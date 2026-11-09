"""Yiddish currency phrases with independently sourced unit forms."""

from hyperion.text_norm.yiddish_number_normalizer import (
    YiddishDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.yiddish_text_normalizer import YiddishTextNormalizer


def test_yiddish_explicit_whole_currency_amounts():
    normalize = YiddishDigitsToWordsNumberNormalizer()
    examples = {
        "USD 1": "איין אמעריקאנער דאלאר",
        "US$ 5": "פֿינף אמעריקאנער דאלארן",
        "2 EUR": "צװײ אייראָס",
        "CHF 6": "זעקס פֿראַנק",
        "10 RUB": "צען רובל",
        "GBP 1": "איין פֿונט שטערלינג",
        "2 GBP": "צװײ פֿונט שטערלינג",
        "USD 101": "הונדערט אײנס אמעריקאנער דאלארן",
        "-USD 5": "מינוס פֿינף אמעריקאנער דאלארן",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected


def test_yiddish_explicit_euro_cents():
    """Use sourced Yiddish euro plural and invariant cent forms."""
    normalize = YiddishDigitsToWordsNumberNormalizer()
    examples = {
        "EUR 1.25": "איין אייראָ און פֿינף און צוואנציק סענט",
        "€ 2.05": "צװײ אייראָס און פֿינף סענט",
        "0.01 EUR": "אײנס סענט",
        "EUR 5.00": "פֿינף אייראָס",
        "−EUR 1.50": "מינוס איין אייראָ און פופציק סענט",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected

    for unsupported in ("EUR 1.005", "€ 01.50"):
        assert normalize(unsupported) == unsupported


def test_yiddish_explicit_canadian_dollar_amounts():
    """Expand CAD only for its unambiguous code and qualified symbol."""
    normalize = YiddishDigitsToWordsNumberNormalizer()
    examples = {
        "CAD 1": "איין קאַנאַדישער דאָלאַר",
        "CA$ 2": "צװײ קאַנאַדישע דאָלאַר",
        "3 CAD": "דרײַ קאַנאַדישע דאָלאַר",
        "−CAD 5": "מינוס פֿינף קאַנאַדישע דאָלאַר",
        "CAD 1.50": "איין קאַנאַדישער דאָלאַר און פופציק סענט",
        "CA$ 0.05": "פֿינף סענט",
        "1.01 CAD": "איין קאַנאַדישער דאָלאַר און אײנס סענט",
        "-CAD 2.25": "מינוס צװײ קאַנאַדישע דאָלאַר און פֿינף און צוואנציק סענט",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected

    # A bare dollar sign is ambiguous between the Canadian and US dollars.
    assert normalize("$5") == "$5"


def test_yiddish_explicit_israeli_shekel_whole_amounts():
    """Use the sourced masculine Yiddish shekel form for explicit ILS markers."""
    normalize = YiddishDigitsToWordsNumberNormalizer()
    examples = {
        "ILS 0": "נול שקלים",
        "ILS 1": "איין שקל",
        "ILS 2": "צװײ שקלים",
        "₪ 5": "פֿינף שקלים",
        "NIS 21": "איין און צוואנציק שקלים",
        "−ILS 2": "מינוס צװײ שקלים",
        "ILS 1,000": "טויזנט שקלים",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected


def test_yiddish_israeli_shekel_supported_minor_units_and_preservation():
    """Render configured Israeli shekel amounts and preserve invalid forms."""
    normalize = YiddishDigitsToWordsNumberNormalizer()
    assert normalize("ILS 1.50") == "איין שקל און פופציק אגורות"
    assert normalize("₪0.10") == "צען אגורות"
    for source in ("ILS 01", "₪ 1.234", "₪5%"):
        assert normalize(source) == source


def test_yiddish_explicit_usd_cents():
    normalize = YiddishDigitsToWordsNumberNormalizer()
    examples = {
        "USD 5.25": "פֿינף אמעריקאנער דאלארן און פֿינף און צוואנציק סענט",
        "US$ 0.50": "פופציק סענט",
        "-USD 1.05": "מינוס איין אמעריקאנער דאלאר און פֿינף סענט",
        "1.20 USD": "איין אמעריקאנער דאלאר און צוואַנציק סענט",
        "USD 1,234.56": (
            "טויזנט צװײ הונדערט פֿיר און דרײַסיק אמעריקאנער דאלארן און "
            "זעקס און פופציק סענט"
        ),
        "USD 5.00": "פֿינף אמעריקאנער דאלארן",
        "USD 100000000000": "הונדערט ביליאָן אמעריקאנער דאלארן",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected


def test_yiddish_explicit_swiss_franc_rappen_amounts():
    """Use the Yiddish Swiss Jewish guide's term ``ראפן`` for Rappen."""
    normalize = YiddishDigitsToWordsNumberNormalizer()
    examples = {
        "CHF 1.25": "איין פֿראַנק און פֿינף און צוואנציק ראפן",
        "CHF 0.05": "פֿינף ראפן",
        "−CHF 2.50": "מינוס צװײ פֿראַנק און פופציק ראפן",
        "1.01 CHF": "איין פֿראַנק און אײנס ראפן",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected

    for unsupported in ("CHF 1.005", "CHF 01.50", "CHF 1.50%"):
        assert normalize(unsupported) == unsupported


def test_yiddish_unsupported_and_ambiguous_currency_expressions_are_preserved():
    normalize = YiddishDigitsToWordsNumberNormalizer()
    for source in (
        "$5",
        "GBP 5.25",
        "£5",
        "USD 5.255",
        "USD 01",
        "USD 5%",
    ):
        assert normalize(source) == source


def test_yiddish_text_pipeline_expands_explicit_currency():
    assert YiddishTextNormalizer()("איך האָב USD 5.") == (
        "איך האָב פֿינף אמעריקאנער דאלארן"
    )
    assert YiddishTextNormalizer()("איך האָב USD 5.25.") == (
        "איך האָב פֿינף אמעריקאנער דאלארן און פֿינף און צוואנציק סענט"
    )
    assert YiddishTextNormalizer()("איך האָב CHF 1.25.") == (
        "איך האָב איין פֿראַנק און פֿינף און צוואנציק ראפן"
    )
    assert YiddishTextNormalizer()("איך האָב € 2.05.") == (
        "איך האָב צװײ אייראָס און פֿינף סענט"
    )
    assert YiddishTextNormalizer()("איך האָב GBP 2.") == ("איך האָב צװײ פֿונט שטערלינג")
    assert YiddishTextNormalizer()("איך האָב ILS 2.") == "איך האָב צװײ שקלים"
    assert YiddishTextNormalizer()("איך האָב CA$ 2.") == (
        "איך האָב צװײ קאַנאַדישע דאָלאַר"
    )
