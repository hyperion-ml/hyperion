"""Positive-sign Slovenian readings across supported expression types.

The dictionary entry for ``plus`` defines its use as the positive sign:
https://fran.si/iskanje?FilteredDictionaryIds=130&FilteredDictionaryIds=131&Query=plus&View=2

Slovenian orthographic guidance gives the positive-sign reading and applies it
to scientific notation:
https://www.cjvt.si/digitalizirani-viri/wp-content/uploads/sites/30/2025/04/Slovenski-pravopis-1950.pdf
"""

from hyperion.text_norm.slovenian_number_normalizer import (
    SlovenianDigitsToWordsNumberNormalizer,
)


def test_slovenian_explicit_positive_signs_are_spoken() -> None:
    normalize = SlovenianDigitsToWordsNumberNormalizer()
    examples = {
        "+2": "plus dve",
        "+2,5": "plus dve celi pet",
        "+25%": "plus petindvajset odstotkov",
        "+1,5%": "plus ena cela pet odstotka",
        "+€1,50": "plus en evro in petdeset centov",
        "+1,2e+3": "plus ena cela dve krat deset na potenco plus tri",
        "1e3": "ena krat deset na potenco tri",
        "-2E+3": "minus dve krat deset na potenco plus tri",
        "−2,05E−4": "minus dve celi nič pet krat deset na potenco minus štiri",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected


def test_slovenian_signed_number_parser_preserves_arithmetic_and_identifiers() -> None:
    normalize = SlovenianDigitsToWordsNumberNormalizer()
    for source in ("2+3", "2024-01-02", "01,5", "+1.5"):
        assert normalize(source) == source


def test_slovenian_decimal_readings_follow_orthographic_examples() -> None:
    normalize = SlovenianDigitsToWordsNumberNormalizer()
    assert normalize("2,5") == "dve celi pet"
    assert normalize("6,01") == "šest celih nič ena"
    assert normalize("19,3%") == "devetnajst celih tri odstotka"
    assert normalize("1,123456789012345678") == (
        "ena cela ena dve tri štiri pet šest sedem osem devet nič ena "
        "dve tri štiri pet šest sedem osem"
    )
