"""Tests for Portuguese numeric ordinal abbreviation conversion."""

from hyperion.text_norm.portuguese_number_normalizer import (
    PortugueseDigitsToWordsNumberNormalizer,
)


def test_portuguese_numeric_ordinals_through_twentieth():
    normalize = PortugueseDigitsToWordsNumberNormalizer()
    expected = {
        "1.º": "primeiro",
        "1.ª": "primeira",
        "2.º": "segundo",
        "3.ª": "terceira",
        "4.º": "quarto",
        "5.ª": "quinta",
        "6.º": "sexto",
        "7.ª": "sétima",
        "8.º": "oitavo",
        "9.ª": "nona",
        "10.º": "décimo",
        "11.º": "décimo primeiro",
        "12.ª": "décima segunda",
        "13.º": "décimo terceiro",
        "14.ª": "décima quarta",
        "15.º": "décimo quinto",
        "16.ª": "décima sexta",
        "17.º": "décimo sétimo",
        "18.ª": "décima oitava",
        "19.º": "décimo nono",
        "20.ª": "vigésima",
    }
    for source, output in expected.items():
        assert normalize(source) == output


def test_portuguese_ordinals_preserve_unsupported_and_identifier_forms():
    normalize = PortugueseDigitsToWordsNumberNormalizer()
    for source in ("0.º", "21.º", "100.º", "01.º", "1.2", "1º", "1ª"):
        assert normalize(source) == source

    assert normalize("Artigo 1.º e secção 12.ª") == (
        "Artigo primeiro e secção décima segunda"
    )
