"""Tests for explicitly marked Turkish lira amounts with scale words."""

from hyperion.text_norm.turkish_number_normalizer import (
    TurkishDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.turkish_text_normalizer import TurkishTextNormalizer


def test_turkish_scaled_try_amounts_use_exact_scale_arithmetic():
    normalize = TurkishDigitsToWordsNumberNormalizer()
    normalize_text = TurkishTextNormalizer()
    examples = {
        "1,5 milyon TL": "bir milyon beş yüz bin türk lirası",
        "₺1,5 milyon": "bir milyon beş yüz bin türk lirası",
        "-2 milyon TRY": "eksi iki milyon türk lirası",
        "1,25 bin TL": "bin iki yüz elli türk lirası",
        "0,5 milyar TL": "beş yüz milyon türk lirası",
        "1 kentilyon TL": "bir kentilyon türk lirası",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source
        assert normalize_text(source) == expected, source


def test_turkish_scaled_try_amounts_preserve_ambiguous_or_unsupported_forms():
    normalize = TurkishDigitsToWordsNumberNormalizer()
    for source in (
        "1,555 milyon TL",
        "01,5 milyon TL",
        "1000 kentilyon TL",
        "1,5 milyon USD",
    ):
        assert normalize(source) == source, source

    assert normalize("1,5 milyon") == "bir virgül beş milyon"
