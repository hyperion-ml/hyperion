"""Regression coverage for sourced Swahili numeric-expression conventions.

Decimal examples follow the cited Tanzanian mathematics text and Swahili
grammar references. Currency wording follows CLDR's country-specific names and
Swahili price examples. Scientific wording is a deterministic composition of
the sourced Swahili terms for multiplication and exponents. The Uganda NCDC
mathematics textbook explicitly reads ``+2`` as ``chanya mbili``; tests apply
that sign convention to supported currency and percentage phrases.
"""

from hyperion.text_norm.swahili_number_normalizer import (
    SwahiliDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.swahili_text_normalizer import SwahiliTextNormalizer


def test_swahili_decimals_preserve_each_written_fraction_digit() -> None:
    normalize = SwahiliDigitsToWordsNumberNormalizer()
    examples = {
        "2.01": "mbili nukta sifuri moja",
        "1.234": "moja nukta mbili tatu nne",
        "0.08": "sifuri nukta sifuri nane",
        "18.4%": "asilimia kumi na nane nukta nne",
        "-2.5": "hasi mbili nukta tano",
        "+5": "chanya tano",
        "+2.05": "chanya mbili nukta sifuri tano",
        "−5": "hasi tano",
        "+5%": "chanya asilimia tano",
        "-12.5%": "hasi asilimia kumi na mbili nukta tano",
    }
    for numeral, words in examples.items():
        assert normalize(numeral) == words
        assert SwahiliTextNormalizer()(numeral) == words


def test_swahili_explicit_currency_codes_preserve_country_identity() -> None:
    normalize = SwahiliDigitsToWordsNumberNormalizer()
    examples = {
        "KES 1": "shilingi ya Kenya moja",
        "KES 2": "shilingi za Kenya mbili",
        "KES 1.50": "shilingi ya Kenya moja na senti hamsini",
        "KES 0.50": "shilingi za Kenya sifuri na senti hamsini",
        "KES 2.05": "shilingi za Kenya mbili na senti tano",
        "TZS 1.25": "shilingi ya Tanzania moja na senti ishirini na tano",
        "-TZS 2.05": "hasi shilingi za Tanzania mbili na senti tano",
        "+KES 2.05": "chanya shilingi za Kenya mbili na senti tano",
        "USD 1.50": "dola ya Marekani moja na senti hamsini",
        "+USD 1.50": "chanya dola ya Marekani moja na senti hamsini",
        "US$0.05": "dola za Marekani sifuri na senti tano",
        "UGX 1": "shilingi ya Uganda moja",
        "RWF 1": "faranga ya Rwanda moja",
        "BIF 1": "faranga ya Burundi moja",
        "CDF 1": "faranga ya Kongo moja",
        "KMF 1": "faranga ya Komoro moja",
        "MZN 1": "metikali ya Msumbiji moja",
        "SOS 1": "shilingi ya Somalia moja",
        "SSP 1": "pauni ya Sudan Kusini moja",
        "SSP 2": "pauni za Sudan Kusini mbili",
        "+SSP 2": "chanya pauni za Sudan Kusini mbili",
        "MWK 1": "kwacha ya Malawi moja",
        "MWK 2": "kwacha za Malawi mbili",
        "MWK 1.50": "kwacha ya Malawi moja na tambala hamsini",
        "ZMW 1": "kwacha ya Zambia moja",
        "ZMW 2": "kwacha za Zambia mbili",
        "ZMW 2.05": "kwacha za Zambia mbili na ngwee tano",
        "-ZMW 0.01": "hasi kwacha za Zambia sifuri na ngwee moja",
    }
    for numeral, words in examples.items():
        assert normalize(numeral) == words
        assert SwahiliTextNormalizer()(numeral) == words


def test_swahili_scientific_notation_preserves_exponent_and_signs() -> None:
    normalize = SwahiliDigitsToWordsNumberNormalizer()
    examples = {
        "1.5e-6": "moja nukta tano mara kumi kipeo cha hasi sita",
        "1.5×10^3": "moja nukta tano mara kumi kipeo cha tatu",
        "1e+3": "moja mara kumi kipeo cha chanya tatu",
        "+1.5e+2": "chanya moja nukta tano mara kumi kipeo cha chanya mbili",
    }
    for numeral, words in examples.items():
        assert normalize(numeral) == words


def test_swahili_preserves_unsupported_or_ambiguous_numeric_syntax() -> None:
    normalize = SwahiliDigitsToWordsNumberNormalizer()
    for numeral in (
        "01.5",
        "+01.5",
        "1,234.56",
        "KES 01.50",
        "KES 1.005",
        "++KES 1",
        "+5 + 2",
        "5 + 2",
        "SSP 1.50",
        "$2.50",
        "1e+",
        "2024-05-01",
    ):
        assert normalize(numeral) == numeral
