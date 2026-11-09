"""Regression tests for Ukrainian scientific-notation expansion."""

import pytest

from hyperion.text_norm.ukrainian_number_normalizer import (
    UkrainianDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.ukrainian_text_normalizer import UkrainianTextNormalizer


@pytest.mark.parametrize(
    "source, expected",
    [
        ("1e3", "один помножити на десять у степені три"),
        (
            "1,25e-3",
            "одна ціла двадцять п'ять сотих помножити на десять у степені мінус три",
        ),
        (
            "−2,5E+4",
            "мінус дві цілих п'ять десятих помножити на десять у степені плюс чотири",
        ),
        (
            "+1.20e+03",
            "плюс одна ціла двадцять сотих помножити на десять у степені плюс три",
        ),
        ("1×10^3", "один помножити на десять у степені три"),
        (
            "8,85×10^-12",
            "вісім цілих вісімдесят п'ять сотих помножити на десять у степені мінус дванадцять",
        ),
        (
            "−4,592E+02",
            "мінус чотири цілих п'ятсот дев'яносто дві тисячних помножити на десять у степені плюс два",
        ),
    ],
)
def test_ukrainian_scientific_notation(source, expected):
    normalize = UkrainianDigitsToWordsNumberNormalizer()
    assert normalize(source) == expected


@pytest.mark.parametrize(
    "source",
    [
        "01e3",  # leading zero is not a normalized coefficient
        "0,5e2",  # normalized coefficient must be at least one
        "10e3",  # normalized coefficient must be below ten
        "1e1000000000000",  # exponent exceeds the supported cardinal range
        "1e1000000000000%",
        "UAH 1e3%",  # currency and percentage attachment remains ambiguous
        "1e3% UAH",
        "UAH 1e3",  # currency-attached scientific phrasing is not validated
        "1e",  # malformed exponent
        "1,23456e3",  # mantissa precision exceeds the decimal renderer's range
    ],
)
def test_ukrainian_unsupported_scientific_notation_is_preserved(source):
    normalize = UkrainianDigitsToWordsNumberNormalizer()
    assert normalize(source) == source


def test_ukrainian_scientific_notation_through_text_normalizer():
    normalize = UkrainianTextNormalizer()
    assert normalize("Значення: 1,25e-3.") == (
        "значення одна ціла двадцять пять сотих помножити на десять у степені мінус три"
    )


def test_ukrainian_scientific_percentages_keep_exponent_and_agreement():
    examples = {
        "1e3%": "один помножити на десять у степені три відсотків",
        "2e0%": "два помножити на десять у степені нуль відсотки",
        "1e0%": "один помножити на десять у степені нуль відсоток",
        "−1,25×10^-2%": (
            "мінус одна ціла двадцять п'ять сотих помножити на десять "
            "у степені мінус два відсотка"
        ),
        "+2,5e+1%": (
            "плюс дві цілих п'ять десятих помножити на десять у степені "
            "плюс один відсотків"
        ),
        "1,20e+1%": (
            "одна ціла двадцять сотих помножити на десять у степені "
            "плюс один відсотків"
        ),
    }
    normalize = UkrainianDigitsToWordsNumberNormalizer()
    text_normalize = UkrainianTextNormalizer()
    for source, expected in examples.items():
        assert normalize(source) == expected, source
        expected_text = expected.replace("п'ять", "пять")
        assert text_normalize(source) == expected_text, source


@pytest.mark.parametrize("source", ["UAH 1e3%", "1e3% UAH", "1e3% PLN"])
def test_ukrainian_currency_scientific_percentages_remain_atomic(source):
    assert UkrainianDigitsToWordsNumberNormalizer()(source) == source
    assert UkrainianTextNormalizer()(source) == source.lower()
