"""Regression tests for scaled rupiah amounts in Indonesian notation."""

from hyperion.text_norm.indonesian_number_normalizer import (
    IndonesianDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.indonesian_text_normalizer import IndonesianTextNormalizer


def test_indonesian_scaled_rupiah_amounts():
    normalize = IndonesianDigitsToWordsNumberNormalizer()
    examples = {
        "Rp 1 juta": "satu juta rupiah",
        "IDR 1,5 juta rupiah": "satu juta lima ratus ribu rupiah",
        "IDR 1,5 juta": "satu juta lima ratus ribu rupiah",
        "Rp 2 miliar": "dua miliar rupiah",
        "Rp -1,25 juta": "minus satu juta dua ratus lima puluh ribu rupiah",
        "Rp 0,5 triliun": "lima ratus miliar rupiah",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected


def test_indonesian_unsupported_scaled_rupiah_is_preserved():
    normalize = IndonesianDigitsToWordsNumberNormalizer()
    for source in (
        "Rp 1 triliun",
        "Rp 1,234 juta",
        "Rp 01 juta",
        "Rp 1,2345 juta",
        "Rp +1 juta",
        "Rp 1 juta2",
    ):
        assert normalize(source) == source


def test_indonesian_scaled_rupiah_through_text_normalizer():
    normalize = IndonesianTextNormalizer()
    assert normalize("Harga Rp 1,5 juta.") == ("harga satu juta lima ratus ribu rupiah")
