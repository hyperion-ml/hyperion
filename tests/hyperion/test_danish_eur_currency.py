"""Tests for explicitly marked Danish EUR amounts."""

from hyperion.text_norm.danish_number_normalizer import (
    DanishDigitsToWordsNumberNormalizer,
)


def test_danish_explicit_eur_amounts():
    normalize = DanishDigitsToWordsNumberNormalizer()
    examples = {
        "EUR 1": "en euro",
        "2 EUR": "to euro",
        "€1,01": "en euro og en cent",
        "EUR 0,05": "fem cent",
        "EUR 0,00": "nul euro",
        "-EUR 1.234,50": "minus et tusinde to hundrede og fireogtredive euro og halvtreds cent",
        "+€2": "plus to euro",
        "EUR 1,234": "EUR 1,234",
        "EUR 1,000,000": "EUR 1,000,000",
    }

    for source, expected in examples.items():
        assert normalize(source) == expected, source


def test_danish_euro_does_not_change_krone_locale_policy():
    normalize = DanishDigitsToWordsNumberNormalizer()

    assert normalize("kr 1") == "kr 1"
    assert normalize("DKK 1") == "en krone"
