"""Regression tests for explicit Canadian-dollar expansion in French."""

from hyperion.text_norm.french_number_normalizer import (
    FrenchDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.french_text_normalizer import FrenchTextNormalizer


def test_french_explicit_cad_currency_amounts():
    normalize = FrenchDigitsToWordsNumberNormalizer()
    examples = {
        "CAD 1": "un dollar canadien",
        "2 CAD": "deux dollars canadiens",
        "CAD 12,50": "douze dollars canadiens et cinquante cents",
        "1 250,05 $ CA": "mille deux cent cinquante dollars canadiens et cinq cents",
        "$ CAN 0,50": "zéro dollar canadien et cinquante cents",
        "−CAD 0,50": "moins zéro dollar canadien et cinquante cents",
        "−CAD 3,01": "moins trois dollars canadiens et un cent",
        "CAD 1 000 000": "un million de dollars canadiens",
        "CAD 0,00": "zéro dollar canadien",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    assert FrenchTextNormalizer()("Coût : 12,50 CAD.") == (
        "coût douze dollars canadiens et cinquante cents"
    )


def test_french_cad_requires_an_unambiguous_marker_and_valid_precision():
    normalize = FrenchDigitsToWordsNumberNormalizer()
    for source in (
        "$ 12,50",
        "$US 12,50",
        "CAD 1,234",
        "CAD 01,50",
    ):
        assert normalize(source) == source

    assert normalize("USD 12,50") == ("douze dollars des États-Unis et cinquante cents")


def test_french_explicit_regional_currency_codes():
    normalize = FrenchDigitsToWordsNumberNormalizer()
    examples = {
        "XOF 1": "un franc CFA BCEAO",
        "XOF 2": "deux francs CFA BCEAO",
        "-XAF 1 250": "moins mille deux cent cinquante francs CFA BEAC",
        "XPF 1": "un franc CFP",
        "250 XPF": "deux cent cinquante francs CFP",
        "DZD 1": "un dinar algérien",
        "MAD 2": "deux dirhams marocains",
        "TND 3": "trois dinars tunisiens",
        "HTG 4": "quatre gourdes haïtiennes",
        "DJF 5": "cinq francs djiboutiens",
        "KMF 6": "six francs comoriens",
        "MGA 7": "sept ariarys malgaches",
        "GNF 8": "huit francs guinéens",
        "BIF 9": "neuf francs burundais",
        "CDF 10": "dix francs congolais",
        "RWF 11": "onze francs rwandais",
        "MUR 12": "douze roupies mauriciennes",
        "SCR 13": "treize roupies des Seychelles",
        "MRU 14": "quatorze ouguiyas mauritaniens",
        "USD 10": "dix dollars des États-Unis",
        "XOF 1,50": "XOF 1,50",
        "XAF 1,234": "XAF 1,234",
        "MAD 001": "MAD 001",
        "TND 1 23": "TND 1 23",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    text_normalize = FrenchTextNormalizer()
    assert text_normalize("Prix: 250 XPF.") == "prix deux cent cinquante francs cfp"
    assert text_normalize("Montant XOF 1,50") == "montant xof 1,50"
    assert text_normalize("Prix : MAD 2") == "prix deux dirhams marocains"
