"""Explicit USD and EUR amount readings in Eastern Armenian."""

from hyperion.text_norm.armenian_number_normalizer import (
    ArmenianDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.armenian_text_normalizer import ArmenianTextNormalizer


def test_armenian_explicit_usd_and_eur_amounts() -> None:
    normalize = ArmenianDigitsToWordsNumberNormalizer()
    examples = {
        "USD 1,87": "մեկ ԱՄՆ դոլար ութսունյոթ ցենտ",
        "US$ 0,05": "զրո ԱՄՆ դոլար հինգ ցենտ",
        "EUR 2069,18": "երկու հազար վաթսունինը եվրո տասնութ ցենտ",
        "€1,00": "մեկ եվրո զրո ցենտ",
        "CAD 2,05": "երկու կանադական դոլար հինգ ցենտ",
        "CA$ 1": "մեկ կանադական դոլար",
        "AUD 3,50": "երեք ավստրալիական դոլար հիսուն ցենտ",
        "A$ 1": "մեկ ավստրալիական դոլար",
        "GBP 1": "մեկ ֆունտ ստեռլինգ",
        "GBP 1.05": "մեկ ֆունտ ստեռլինգ եւ հինգ պենս",
        "RUB 1,50": "մեկ ռուսական ռուբլի հիսուն կոպեկ",
        "₽ 0,05": "զրո ռուսական ռուբլի հինգ կոպեկ",
        "100,25 RUB": "հարյուր ռուսական ռուբլի քսանհինգ կոպեկ",
        "28 642.87 GBP": (
            "քսանութ հազար վեց հարյուր քառասուներկու ֆունտ ստեռլինգ "
            "եւ ութսունյոթ պենս"
        ),
        "-USD 2,50": "մինուս երկու ԱՄՆ դոլար հիսուն ցենտ",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected


def test_armenian_foreign_currency_amounts_preserve_ambiguous_or_unsupported_forms() -> (
    None
):
    normalize = ArmenianDigitsToWordsNumberNormalizer()
    for source in (
        "$1,50",
        "USD 1.50",
        "USD 1,234",
        "EUR 01,50",
        "USD 1,2345",
        "CAD 01,50",
        "AUD 1,234",
        "£1.50",
        "GBP 01.50",
        "GBP 1.234",
        "GBP 1,234",
        "RUB 01,50",
        "RUB 1,234",
    ):
        assert normalize(source) == source


def test_armenian_text_normalizer_expands_explicit_foreign_currencies() -> None:
    normalize = ArmenianTextNormalizer()
    assert normalize("Արժեքը EUR 2069,18 է։") == (
        "արժեքը երկու հազար վաթսունինը եվրո տասնութ ցենտ է"
    )
    assert normalize("A$ 3,50.") == "երեք ավստրալիական դոլար հիսուն ցենտ"
    assert normalize("GBP 1.05.") == "մեկ ֆունտ ստեռլինգ եւ հինգ պենս"
    assert normalize("արժեքը RUB 1,50 է։") == (
        "արժեքը մեկ ռուսական ռուբլի հիսուն կոպեկ է"
    )
