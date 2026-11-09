"""Tests for explicit Canadian-dollar rendering in Vietnamese."""

from hyperion.text_norm.vietnamese_number_normalizer import (
    VietnameseDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.vietnamese_text_normalizer import VietnameseTextNormalizer


def test_vietnamese_spells_explicit_cad_amounts():
    normalize = VietnameseDigitsToWordsNumberNormalizer()
    examples = {
        "CAD 1": "một đô la canada",
        "CAD 1,01": "một đô la canada và một cent",
        "CA$ 2,50": "hai đô la canada và năm mươi cent",
        "−CAD 0,05": "âm không đô la canada và năm cent",
        "+CA$ 1,50": "dương một đô la canada và năm mươi cent",
        "1.234,56 CAD": (
            "một nghìn hai trăm ba mươi bốn đô la canada và năm mươi sáu cent"
        ),
        "CAD ١,٢٥": "một đô la canada và hai mươi lăm cent",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected

    assert VietnameseTextNormalizer()("Tổng: CA$ 2,50") == (
        "tổng hai đô la canada và năm mươi cent"
    )


def test_vietnamese_preserves_ambiguous_or_invalid_cad_amounts():
    normalize = VietnameseDigitsToWordsNumberNormalizer()
    for source in ("$1,50", "CAD 01,50", "CAD 1,005", "CA$ 1,000", "1,50 CA$"):
        assert normalize(source) == source
