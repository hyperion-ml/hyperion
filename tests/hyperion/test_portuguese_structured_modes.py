import pytest

from hyperion.text_norm.normalization_diagnostics import collect_diagnostics
from hyperion.text_norm.portuguese_number_normalizer import (
    PortugueseDigitsToWordsNumberNormalizer,
)


@pytest.mark.parametrize(
    "date_order,source,expected",
    [
        (
            "DMY",
            "29/02/2024",
            "vinte e nove de fevereiro de dois mil e vinte e quatro",
        ),
        (
            "DMY",
            "01/01/2024",
            "primeiro de janeiro de dois mil e vinte e quatro",
        ),
        (
            "YMD",
            "2024-02-29",
            "vinte e nove de fevereiro de dois mil e vinte e quatro",
        ),
        (
            "MDY",
            "02/29/2024",
            "vinte e nove de fevereiro de dois mil e vinte e quatro",
        ),
    ],
)
def test_portuguese_dates_follow_explicit_input_order(date_order, source, expected):
    normalizer = PortugueseDigitsToWordsNumberNormalizer(date_order=date_order)

    assert normalizer(source) == expected


def test_portuguese_dates_are_preserved_when_order_is_unspecified():
    normalizer = PortugueseDigitsToWordsNumberNormalizer()

    assert normalizer("29/02/2024") == "29/02/2024"


@pytest.mark.parametrize(
    "source",
    [
        "31/04/2024",
        "29/02/2023",
        "01/01/0999",
        "01/01/24",
        "2024-02-29-extra",
        "2024-02-29 12:30 UTC",
    ],
)
def test_portuguese_dates_preserve_invalid_or_unsupported_expressions(source):
    normalizer = PortugueseDigitsToWordsNumberNormalizer(date_order="YMD")

    assert normalizer(source) == source


def test_portuguese_date_diagnostics_do_not_change_normalized_text():
    normalizer = PortugueseDigitsToWordsNumberNormalizer(date_order="DMY")
    expected = normalizer("29/02/2024")
    result = collect_diagnostics(normalizer, "29/02/2024")

    assert result.text == expected
    assert len(result.events) == 1
    assert result.events[0].rule == "gregorian_date"


def test_portuguese_simple_fractions_use_validated_denominator_forms():
    normalizer = PortugueseDigitsToWordsNumberNormalizer(fraction_mode="common")

    assert normalizer("1/2") == "um meio"
    assert normalizer("3/4") == "três quartos"
    assert normalizer("5/16") == "cinco dezasseis avos"
    assert normalizer("1/1") == "um inteiro"
    assert normalizer("2/2") == "dois meios"
    assert normalizer("−1/4") == "menos um quarto"


def test_portuguese_fraction_mode_preserves_unsupported_or_ambiguous_forms():
    normalizer = PortugueseDigitsToWordsNumberNormalizer(fraction_mode="common")

    for value in (
        "1/0",
        "1/7",
        "1 1/2",
        "1 1/2 kg",
        "1/2kg",
        "2024-02-29",
    ):
        assert normalizer(value) == value


def test_portuguese_default_fraction_mode_preserves_simple_fractions():
    normalizer = PortugueseDigitsToWordsNumberNormalizer()

    assert normalizer("3/4") == "3/4"


def test_portuguese_fraction_diagnostics_do_not_change_normalized_text():
    normalizer = PortugueseDigitsToWordsNumberNormalizer(fraction_mode="common")
    expected = normalizer("3/4")
    result = collect_diagnostics(normalizer, "3/4")

    assert result.text == expected
    assert len(result.events) == 1
    assert result.events[0].rule == "simple_fraction"
