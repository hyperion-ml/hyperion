"""Explicit ZMW currency literals preserve identity in Shona normalization."""

from hyperion.text_norm.shona_number_normalizer import (
    ShonaDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.shona_text_normalizer import ShonaTextNormalizer


def test_shona_expands_zmw_cardinals_and_exact_decimal_values() -> None:
    normalize = ShonaDigitsToWordsNumberNormalizer()
    examples = {
        "ZMW 0": "zai ZMW",
        "ZMW 1": "motsi ZMW",
        "1 ZMW": "motsi ZMW",
        "ZMW 125": "zana nemakumi maviri neshanu ZMW",
        "−ZMW 2": "mainasi piri ZMW",
        "ZMW 1.50": "motsi chimiso shanu ziro ZMW",
        "0.05 ZMW": "ziro chimiso ziro shanu ZMW",
        "−ZMW 2.05": "mainasi piri chimiso ziro shanu ZMW",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected


def test_shona_preserves_unsupported_zmw_amounts() -> None:
    normalize = ShonaDigitsToWordsNumberNormalizer()
    for source in (
        "ZMW 01.00",
        "ZMW 01",
        "ZMW 01.50",
        "ZMW 1.500",
        "ZMW 1,50",
        "+ZMW 1",
        "-ZMW -1",
        "ZMW 2024-01-02",
    ):
        assert normalize(source) == source


def test_shona_text_normalizer_preserves_zmw_code() -> None:
    assert ShonaTextNormalizer()("Mutengo: ZMW 1.50.") == (
        "mutengo motsi chimiso shanu ziro ZMW"
    )
