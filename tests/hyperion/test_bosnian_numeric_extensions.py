"""Regression checks for researched Bosnian numeric expression support."""

from hyperion.text_norm.bosnian_number_normalizer import (
    BosnianDigitsToWordsNumberNormalizer,
)


def test_bosnian_decimal_sign_and_percent_reading() -> None:
    normalize = BosnianDigitsToWordsNumberNormalizer()
    cases = {
        "0,5": "nula zarez pet",
        "12,03": "dvanaest zarez nula tri",
        "-2,5": "minus dva zarez pet",
        "−0,05%": "minus nula zarez nula pet posto",
        "25 %": "dvadeset pet posto",
        "1 234,5": "hiljada dvjesto trideset četiri zarez pet",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected


def test_bosnian_preserves_ambiguous_and_unsupported_numeric_forms() -> None:
    normalize = BosnianDigitsToWordsNumberNormalizer()
    cases = {
        "1.5": "1.5",
        "1,234": "1,234",
        "001,5": "001,5",
        "2024-01-02": "2024-01-02",
        "12:30": "12:30",
        "1000000000000": "1000000000000",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected


def test_bosnian_scientific_notation_preserves_signed_exponent() -> None:
    normalize = BosnianDigitsToWordsNumberNormalizer()
    cases = {
        "1,25e3": ("jedan zarez dva pet puta deset na stepen s eksponentom tri"),
        "−2,5×10^-4": (
            "minus dva zarez pet puta deset na stepen s eksponentom minus četiri"
        ),
        "3E+2": "tri puta deset na stepen s eksponentom plus dva",
        "+3,5e+2": ("plus tri zarez pet puta deset na stepen s eksponentom plus dva"),
        "1,25e": "1,25e",
        "1,25e1000000000000": "1,25e1000000000000",
        "+7": "plus sedam",
        "+0,5": "plus nula zarez pet",
        "+25%": "plus dvadeset pet posto",
        "+1,234": "+1,234",
        "BAM 1e3": "BAM 1e3",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected


def test_bosnian_explicit_bam_amounts_use_local_major_and_minor_units() -> None:
    normalize = BosnianDigitsToWordsNumberNormalizer()
    cases = {
        "BAM 1": "jedna konvertibilna marka",
        "KM 2": "dvije konvertibilne marke",
        "5 KM": "pet konvertibilnih maraka",
        "21 KM": "dvadeset jedna konvertibilna marka",
        "22,05 KM": "dvadeset dvije konvertibilne marke i pet feninga",
        "BAM 1,01": "jedna konvertibilna marka i jedan fening",
        "+BAM 1": "plus jedna konvertibilna marka",
        "+BAM 2,05": "plus dvije konvertibilne marke i pet feninga",
        "BAM 21,21": ("dvadeset jedna konvertibilna marka i dvadeset jedan fening"),
        "1,50 KM": "jedna konvertibilna marka i pedeset feninga",
        "-BAM 1,00": "minus jedna konvertibilna marka",
        "BAM 1.234,56": (
            "hiljada dvjesto trideset četiri konvertibilne marke "
            "i pedeset šest feninga"
        ),
        "BAM 1,234": "BAM 1,234",
        "USD 1": "USD 1",
        "$1": "$1",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected


def test_bosnian_text_normalizer_runs_supported_numeric_forms_before_cleanup() -> None:
    from hyperion.text_norm.bosnian_text_normalizer import BosnianTextNormalizer

    normalize = BosnianTextNormalizer()
    assert normalize("Vrijednost je -2,05.") == "vrijednost je minus dva zarez nula pet"
    assert normalize("Rast je 25 %.") == "rast je dvadeset pet posto"
    assert normalize("Dobit je +7.") == "dobit je plus sedam"
    assert normalize("Podatak: 1,2e-3.") == (
        "podatak jedan zarez dva puta deset na stepen s eksponentom minus tri"
    )
    assert normalize("Cijena BAM 1,50.") == (
        "cijena jedna konvertibilna marka i pedeset feninga"
    )
    assert normalize("Cijena +BAM 1,50.") == (
        "cijena plus jedna konvertibilna marka i pedeset feninga"
    )
