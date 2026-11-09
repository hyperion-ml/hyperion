"""Tests for explicitly marked million- and billion-scale Italian amounts."""

from hyperion.text_norm.italian_number_normalizer import (
    ItalianDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.italian_text_normalizer import ItalianTextNormalizer


def test_italian_scaled_euro_amounts():
    normalize = ItalianDigitsToWordsNumberNormalizer()
    # Italian government publications attest amounts such as ``1,5 milioni di
    # euro``; Treccani documents ``un milione di euro``. The EU and Swiss
    # Italian agreement attests billion-scale ``franchi svizzeri`` constructions.
    examples = {
        "EUR 1 milione": "un milione di euro",
        "EUR 1,5 milioni": "un milione cinquecentomila di euro",
        "1,5 milioni di euro": "un milione cinquecentomila di euro",
        "€ 2 miliardi": "due miliardi di euro",
        "1,234 milioni EUR": "un milione duecentotrentaquattromila di euro",
        "EUR 0,000001 milioni": "un euro",
        "EUR 0,00000001 milioni": "un centesimo",
        "+EUR 1,5 milioni": "più un milione cinquecentomila di euro",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source


def test_italian_scaled_swiss_franc_amounts():
    normalize = ItalianDigitsToWordsNumberNormalizer()
    examples = {
        "CHF 1,5 milioni": "un milione cinquecentomila di franchi svizzeri",
        "1,5 milioni CHF": "un milione cinquecentomila di franchi svizzeri",
        "−CHF 1,5 milioni": "meno un milione cinquecentomila di franchi svizzeri",
        "CHF 1,102 miliardi": "un miliardo centodue milioni di franchi svizzeri",
        "CHF 1,302 miliardi": "un miliardo trecentodue milioni di franchi svizzeri",
        "CHF 0,5 milioni": "cinquecentomila franchi svizzeri",
        "CHF 1.5 milioni": "un milione cinquecentomila di franchi svizzeri",
        "1 miliardo di franchi svizzeri": "un miliardo di franchi svizzeri",
        "+CHF 1,5 milioni": "più un milione cinquecentomila di franchi svizzeri",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source


def test_italian_scaled_currency_preserves_invalid_or_ambiguous_forms():
    normalize = ItalianDigitsToWordsNumberNormalizer()
    for source in (
        "EUR 2 milione",
        "EUR 1 milioni",
        "EUR 01 milioni",
        "EUR 0,000000001 milioni",  # Not an exact cent amount.
        "EUR 1000 miliardi",  # Above the renderer's supported range.
        "CHF 1.234 milioni",  # Dot is ambiguous with Italian grouping.
        "USD 1,5 milioni",
        "EUR +1,5 milioni",
        "+EUR -1,5 milioni",
    ):
        assert normalize(source) == source, source
    assert normalize("+2,5%") == "più due virgola cinque per cento"
    assert normalize("+EUR 2,50") == "più due euro e cinquanta centesimi"
    assert normalize("CHF +2") == "più due franchi svizzeri"
    assert normalize("+CHF 2,50") == "più due franchi svizzeri e cinquanta centesimi"
    assert normalize("EUR +2,50") == "più due euro e cinquanta centesimi"


def test_italian_scaled_currency_works_in_text_normalizer():
    normalize = ItalianTextNormalizer()
    assert normalize("Budget: 1,5 milioni di euro.") == (
        "budget un milione cinquecentomila di euro"
    )
    assert normalize("Costo: CHF 1.5 milioni.") == (
        "costo un milione cinquecentomila di franchi svizzeri"
    )
    assert normalize("Variazione: +EUR 2,50.") == (
        "variazione più due euro e cinquanta centesimi"
    )
