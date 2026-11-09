"""Tests for independently sourced Latvian numeric readings."""

from hyperion.text_norm.latvian_number_normalizer import (
    LatvianDigitsToWordsNumberNormalizer,
)


def test_latvian_decimal_and_negative_percent_readings() -> None:
    normalize = LatvianDigitsToWordsNumberNormalizer()
    assert normalize("2,5") == "divi komats pieci"
    assert normalize("10,25") == "desmit komats divdesmit pieci"
    assert normalize("−2,5%") == "mīnus divi komats pieci procenti"
    assert normalize("-7,5 %") == "mīnus septiņi komats pieci procenti"
    assert normalize("0,05") == "nulle komats nulle pieci"
    assert normalize("2,50") == "divi komats piecdesmit"


def test_latvian_euro_amount_uses_sourced_minor_unit_forms() -> None:
    normalize = LatvianDigitsToWordsNumberNormalizer()
    assert normalize("25,33 EUR") == ("divdesmit pieci eiro un trīsdesmit trīs centi")
    assert normalize("1,00 EUR") == "viens eiro un nulle centu"
    assert normalize("0,01 EUR") == "nulle eiro un viens cents"
    assert normalize("−25,33 EUR") == (
        "mīnus divdesmit pieci eiro un trīsdesmit trīs centi"
    )
    assert normalize("1 234,50 EUR") == (
        "tūkstotis divi simti trīsdesmit četri eiro un piecdesmit centi"
    )


def test_latvian_unsupported_number_forms_remain_atomic() -> None:
    normalize = LatvianDigitsToWordsNumberNormalizer()
    for text in (
        "0012",
        "1,5 EUR",
        "1,234 EUR",
        "1 23",
        "2024.10.22",
        "09:30",
        "1-2",
        "21st",
        "1.234,50 EUR",
    ):
        assert normalize(text) == text
    assert normalize("1e3") == "viens reizināts ar desmit pakāpē trīs"


def test_latvian_text_pipeline_handles_supported_and_protected_forms() -> None:
    from hyperion.text_norm.latvian_text_normalizer import LatvianTextNormalizer

    normalize = LatvianTextNormalizer()
    assert normalize("Izmaiņa ir −2,5%.") == (
        "izmaiņa ir mīnus divi komats pieci procenti"
    )
    assert normalize("Summa ir 25,33 EUR.") == (
        "summa ir divdesmit pieci eiro un trīsdesmit trīs centi"
    )
    assert normalize("Summa ir 1,5 EUR.") == "summa ir 1,5 eur"
    assert normalize("Kods ir 0012.") == "kods ir 0012"
