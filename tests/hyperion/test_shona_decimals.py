"""Shona ordinary decimal support and conservative preservation."""

from hyperion.text_norm.shona_number_normalizer import (
    ShonaDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.shona_text_normalizer import ShonaTextNormalizer


def test_shona_renders_supported_point_decimals() -> None:
    normalize = ShonaDigitsToWordsNumberNormalizer()
    examples = {
        "1.5": "motsi chimiso shanu",
        "2.05": "piri chimiso ziro shanu",
        "1.50": "motsi chimiso shanu ziro",
        "−1.5": "mainasi motsi chimiso shanu",
        "0.5": "ziro chimiso shanu",
        "-0.5": "mainasi ziro chimiso shanu",
    }
    for digits, words in examples.items():
        assert normalize(digits) == words


def test_shona_decimal_full_text_pipeline_is_stable() -> None:
    normalize = ShonaTextNormalizer()
    assert normalize("1.5") == "motsi chimiso shanu"
    assert normalize("Mutengo wa 2.05.") == "mutengo wa piri chimiso ziro shanu"


def test_shona_preserves_unsupported_decimal_syntax() -> None:
    normalize = ShonaDigitsToWordsNumberNormalizer()
    for expression in (
        ".5",
        "01.5",
        "+1.5",
        "1,5",
        "1,234.5",
        "1.1234567890123456789",
        "1000001.5",
        "1/2",
        "2024-05-01",
        "1.2e3",
        "wa2.05",
    ):
        assert normalize(expression) == expression

    assert ShonaTextNormalizer()("wa2.05") == "wa2.05"
