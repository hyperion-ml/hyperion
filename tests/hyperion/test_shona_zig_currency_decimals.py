"""Exact decimal reading for explicitly coded Shona currency amounts."""

from hyperion.text_norm.shona_number_normalizer import (
    ShonaDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.shona_text_normalizer import ShonaTextNormalizer


def test_shona_reads_coded_currency_decimals_and_retains_codes() -> None:
    normalize = ShonaDigitsToWordsNumberNormalizer()
    examples = {
        "ZWG 1.50": "motsi chimiso shanu ziro ZWG",
        "1.05 ZiG": "motsi chimiso ziro shanu ZWG",
        "−ZWG 2.00": "mainasi piri chimiso ziro ziro ZWG",
        "ZWG 0.25": "ziro chimiso piri shanu ZWG",
        "MZN 1.50": "motsi chimiso shanu ziro MZN",
        "2.05 MZN": "piri chimiso ziro shanu MZN",
        "BWP 3.75": "tatu chimiso nomwe shanu BWP",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected


def test_shona_preserves_unsupported_zig_decimal_forms() -> None:
    normalize = ShonaDigitsToWordsNumberNormalizer()
    for source in (
        "ZWG 01.50",
        "ZWG 1.500",
        "ZWG 1,50",
        "+ZWG 1.50",
        "-ZWG -1.50",
        "ZWG 2000000.50",
        "ZWG 2024-01-02",
        "MZN 1.500",
        "MZN 1,50",
        "BWP 01.50",
        "BWP 1.500",
    ):
        assert normalize(source) == source


def test_shona_text_normalizer_reads_zig_decimal_without_dropping_code() -> None:
    assert ShonaTextNormalizer()("Mutengo: ZWG 1.50.") == (
        "mutengo motsi chimiso shanu ziro ZWG"
    )
