"""Regression tests for Russian decimal, percent, and RUB normalization."""

from hyperion.text_norm.russian_number_normalizer import (
    RussianDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.russian_text_normalizer import RussianTextNormalizer


def test_russian_negative_decimals_and_percent_agreement():
    normalize = RussianDigitsToWordsNumberNormalizer()
    examples = {
        "−3,14": "минус три запятая один четыре",
        "1,05": "один запятая ноль пять",
        "0,50%": "ноль запятая пять ноль процентов",
        "1%": "один процент",
        "2%": "два процента",
        "5%": "пять процентов",
        "21%": "двадцать один процент",
        "−2,5%": "минус два запятая пять процента",
        "75 %": "семьдесят пять процентов",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source


def test_russian_explicit_ruble_amounts():
    normalize = RussianDigitsToWordsNumberNormalizer()
    examples = {
        "RUB 1": "один рубль",
        "2 RUB": "два рубля",
        "₽ 5": "пять рублей",
        "12 ₽": "двенадцать рублей",
        "21₽": "двадцать один рубль",
        "22,05 RUB": "двадцать два рубля пять копеек",
        "1,01 RUB": "один рубль одна копейка",
        "RUB 0,50": "пятьдесят копеек",
        "−1 234,50 ₽": "минус одна тысяча двести тридцать четыре рубля пятьдесят копеек",
        "RUB 0,00": "ноль рублей",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    assert RussianTextNormalizer()("Цена: 22,05 RUB.") == (
        "цена двадцать два рубля пять копеек"
    )
    assert RussianTextNormalizer()("Скидка 21%.") == ("скидка двадцать один процент")
    assert RussianTextNormalizer()("Температура −3,14.") == (
        "температура минус три запятая один четыре"
    )


def test_russian_preserves_unsupported_or_ambiguous_numeric_forms():
    normalize = RussianDigitsToWordsNumberNormalizer()
    for source in (
        "RUB 1,234",
        "RUB 01,50",
        "RUB 1.50",
        "2024-03-08",
    ):
        assert normalize(source) == source
    # Explicit USD amounts use the Russian comma-decimal convention; a zero
    # cents value is omitted while retaining the currency identity.
    assert normalize("USD 10,00") == "десять долларов США"
    assert normalize("+5") == "плюс пять"
    assert normalize("1e-6") == "один умножить на десять в степени минус шесть"
