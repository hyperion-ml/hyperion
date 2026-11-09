"""Shona normalization for Mozambique's explicitly coded metical amounts."""

from hyperion.text_norm.shona_number_normalizer import (
    ShonaDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.shona_text_normalizer import ShonaTextNormalizer


def test_shona_spells_supported_whole_mzn_amounts_and_retains_code() -> None:
    normalize = ShonaDigitsToWordsNumberNormalizer()
    examples = {
        "MZN 0": "zai MZN",
        "MZN 1": "motsi MZN",
        "5 MZN": "shanu MZN",
        "−MZN 2": "mainasi piri MZN",
        "MZN 3000000": "mamiriyoni matatu MZN",
        "MZN 1000000000": "bhiriyoni rimwe MZN",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected


def test_shona_preserves_mzn_when_amount_is_unsupported_or_ambiguous() -> None:
    normalize = ShonaDigitsToWordsNumberNormalizer()
    for source in (
        "MZN 1,50",
        "MZN 01",
        "MZN 2000000",
        "+MZN 1",
        "-MZN -1",
    ):
        assert normalize(source) == source


def test_shona_text_normalizer_spells_mzn_amount_without_dropping_code() -> None:
    assert ShonaTextNormalizer()("Mutengo: MZN 5.") == "mutengo shanu MZN"
