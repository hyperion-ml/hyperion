"""Sourced Swahili million and billion currency phrases."""

from hyperion.text_norm.swahili_number_normalizer import (
    SwahiliDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.swahili_text_normalizer import SwahiliTextNormalizer


def test_swahili_explicit_currency_codes_support_million_and_billion_scales() -> None:
    normalize = SwahiliDigitsToWordsNumberNormalizer()
    examples = {
        "KES 14.5 milioni": ("shilingi za Kenya milioni kumi na nne nukta tano"),
        "14.5 milioni KES": ("shilingi za Kenya milioni kumi na nne nukta tano"),
        "KSh 14.5 milioni": ("shilingi za Kenya milioni kumi na nne nukta tano"),
        "TZS 187.5 milioni": (
            "shilingi za Tanzania milioni mia moja na themanini na saba nukta tano"
        ),
        "USD 16.25 milioni": ("dola za Marekani milioni kumi na sita nukta mbili tano"),
        "TZS 222.5 bilioni": (
            "shilingi za Tanzania bilioni mia mbili na ishirini na mbili nukta tano"
        ),
        "-USD 1.5 bilioni": ("hasi dola za Marekani bilioni moja nukta tano"),
        "+KES 1.50 milioni": (
            "chanya shilingi za Kenya milioni moja nukta tano sifuri"
        ),
        "UGX milioni 300": "shilingi za Uganda milioni mia tatu",
        "Shilingi za Uganda (UGX) milioni 300": ("shilingi za Uganda milioni mia tatu"),
        "-UGX bilioni 2": "hasi shilingi za Uganda bilioni mbili",
    }
    for numeral, words in examples.items():
        assert normalize(numeral) == words


def test_swahili_scaled_currency_keeps_unsupported_expressions_intact() -> None:
    normalize = SwahiliDigitsToWordsNumberNormalizer()
    for numeral in (
        "KES 01.5 milioni",
        "USD 1.234 milioni",
        "KES 1000000 milioni",
        "USD 1 million",
        "UGX 2 milioni",
        "UGX milioni 01",
        "UGX milioni 1.5",
        "UGX milioni 1,000",
        "UGX bilioni 1000",
        "KES 1 trilioni",
    ):
        assert normalize(numeral) == numeral


def test_swahili_text_pipeline_expands_scaled_currency_amounts() -> None:
    assert SwahiliTextNormalizer()("Bajeti ni TZS 187.5 milioni.") == (
        "bajeti ni shilingi za Tanzania milioni mia moja na themanini na saba "
        "nukta tano"
    )
    assert (
        SwahiliTextNormalizer()("Shilingi za Uganda (UGX) milioni 300 zilitumika.")
        == "shilingi za Uganda milioni mia tatu zilitumika"
    )
