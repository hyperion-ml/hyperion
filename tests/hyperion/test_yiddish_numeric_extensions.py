"""Regression tests for sourced Yiddish decimal and sign expressions."""

from hyperion.text_norm.yiddish_number_normalizer import (
    YiddishDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.yiddish_text_normalizer import YiddishTextNormalizer


def test_yiddish_decimal_reading_preserves_fractional_digits() -> None:
    """Use the sourced punkt form and retain written fractional precision."""
    normalize = YiddishDigitsToWordsNumberNormalizer()

    assert normalize("0.0") == "נול פּונקט נישט"
    assert normalize("0.1") == "נול פּונקט אײנס"
    assert normalize("0.12") == "נול פּונקט אײנס צװײ"
    assert normalize("1.20") == "אײנס פּונקט צװײ נישט"


def test_yiddish_signed_values_and_percentages() -> None:
    """Render signs and percentages using documented Yiddish math vocabulary."""
    normalize = YiddishDigitsToWordsNumberNormalizer()

    assert normalize("-2") == "מינוס צװײ"
    assert normalize("−2.5") == "מינוס צװײ פּונקט פֿינף"
    assert normalize("+2.5") == "פּלוס צװײ פּונקט פֿינף"
    assert normalize("50%") == "פופציק פּראָצענט"
    assert normalize("-50%") == "מינוס פופציק פּראָצענט"


def test_yiddish_cardinals_and_unsupported_numeric_expressions() -> None:
    """Compose sourced cardinals and preserve identifiers or unsupported forms."""
    normalize = YiddishDigitsToWordsNumberNormalizer()

    assert normalize("42") == "צװײ און פערציק"
    assert normalize("42.5") == "צװײ און פערציק פּונקט פֿינף"

    for text in (
        "042",
        "1/2",
        "2024-01-02",
        "1e3",
        "1E+3",
        "2×10^3",
        "2×10**-3",
        "2×10^",
    ):
        assert normalize(text) == text


def test_yiddish_composes_billion_scale_cardinals() -> None:
    """Compose the billion scale from documented Yiddish large-number rules."""
    normalize = YiddishDigitsToWordsNumberNormalizer()

    assert normalize("2000000000") == "צװײ ביליאָן"
    assert normalize("100000000000") == "הונדערט ביליאָן"
    assert normalize("1000000001") == "ביליאָן אײנס"
    assert normalize("999999999999") == (
        "נײַן הונדערט נײַן און נײַנציק ביליאָן "
        "נײַן הונדערט נײַן און נײַנציק מיליאָן "
        "נײַן הונדערט נײַן און נײַנציק טויזנט "
        "נײַן הונדערט נײַן און נײַנציק"
    )
    assert normalize("1000000000000") == "טריליאָן"


def test_yiddish_text_normalizer_runs_numeric_extensions() -> None:
    """Exercise the digits-to-words expressions through the text pipeline."""
    normalize = YiddishTextNormalizer()
    assert normalize("0.12; 50%") == "נול פּונקט אײנס צװײ פופציק פּראָצענט"
    assert normalize("100000000000") == "הונדערט ביליאָן"


def test_yiddish_masculine_nominative_ordinal_suffixes_1_to_2587():
    normalize = YiddishDigitsToWordsNumberNormalizer()
    examples = {
        "1טער": "ערשטער",
        "1טן": "ערשטן",
        "2טער": "צווייטער",
        "3טער": "דריטער",
        "10טער": "צענטער",
        "19טער": "נײַנצנטער",
        "20סטער": "צוואַנציקסטער",
        "21סטער": "איין און צוואַנציקסטער",
        "25סטן": "פֿינף און צוואַנציקסטן",
        "99סטער": "נײַן און נײַנציקסטער",
        "100סטער": "הונדערטסטער",
        "105טער": "הונדערט פֿינפֿטער",
        "105טן": "הונדערט פֿינפֿטן",
        "123סטער": "הונדערט דרײַ און צוואַנציקסטער",
        "246סטער": "צװײ הונדערט זעקס און פערציקסטער",
        "2587סטער": "צװײ טויזנט פֿינף הונדערט זיבן און אַכציקסטער",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected

    for unsupported in (
        "21טער",
        "100טער",
        "101סטער",
        "2588סטער",
        "21סט",
        "021סטער",
        "2024-10-22",
        "2024-10-25סטן",
    ):
        assert normalize(unsupported) == unsupported

    assert YiddishTextNormalizer()("דער 21סטער טאָג") == (
        "דער איין און צוואַנציקסטער טאָג"
    )
    assert YiddishTextNormalizer()("25סטן פֿעברואַר") == (
        "פֿינף און צוואַנציקסטן פֿעברואַר"
    )
