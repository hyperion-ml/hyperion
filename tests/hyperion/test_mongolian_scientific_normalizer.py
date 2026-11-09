"""Tests for Mongolian scientific-notation readings."""

from hyperion.text_norm.mongolian_number_normalizer import (
    MongolianDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.mongolian_text_normalizer import MongolianTextNormalizer


def test_mongolian_scientific_notation_uses_power_of_ten_terms() -> None:
    normalize = MongolianDigitsToWordsNumberNormalizer()
    assert normalize("1e3") == "нэг үржих аравын гурав зэрэг"
    assert normalize("1.25E-3") == (
        "нэг бүхэл зууны хорин тав үржих аравын сөрөг гурав зэрэг"
    )
    assert normalize("−2 × 10^+4") == ("сөрөг хоёр үржих аравын эерэг дөрөв зэрэг")
    assert normalize("1,5e2") == "нэг бүхэл аравны тав үржих аравын хоёр зэрэг"


def test_mongolian_preserves_unsupported_scientific_expressions() -> None:
    normalize = MongolianDigitsToWordsNumberNormalizer()
    assert normalize("MNT 1e3") == "MNT 1e3"
    assert normalize("1e3 MNT") == "1e3 MNT"
    assert normalize("1e") == "1e"
    assert normalize("1e1000000000001") == "1e1000000000001"


def test_mongolian_text_normalizer_expands_scientific_notation() -> None:
    normalize = MongolianTextNormalizer()
    assert normalize("Судалгаа: 1.25e-3.") == (
        "судалгаа нэг бүхэл зууны хорин тав үржих аравын сөрөг гурав зэрэг"
    )
