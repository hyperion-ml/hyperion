"""Regression tests for Finnish rendering of explicit SEK amounts."""

from hyperion.text_norm.finnish_number_normalizer import (
    FinnishDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.finnish_text_normalizer import FinnishTextNormalizer


def test_finnish_sek_amounts_render_kronor_and_ore():
    normalize = FinnishDigitsToWordsNumberNormalizer()
    examples = {
        "SEK 0": "nolla Ruotsin kruunua",
        "SEK 1": "yksi Ruotsin kruunu",
        "SEK 2": "kaksi Ruotsin kruunua",
        "SEK 1,01": "yksi Ruotsin kruunu yksi äyri",
        "2,50 SEK": "kaksi Ruotsin kruunua viisikymmentä äyriä",
        "SEK 0,50": "viisikymmentä äyriä",
        "−SEK 0,05": "miinus viisi äyriä",
        "+SEK 1,50": "plus yksi Ruotsin kruunu viisikymmentä äyriä",
        "SEK 0,00": "nolla Ruotsin kruunua",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    assert FinnishTextNormalizer()("Hinta on SEK 1,50.") == (
        "hinta on yksi Ruotsin kruunu viisikymmentä äyriä"
    )


def test_finnish_sek_preserves_invalid_amounts():
    normalize = FinnishDigitsToWordsNumberNormalizer()
    for source in ("SEK 1,234", "SEK 1,2345", "SEK 01,50"):
        assert normalize(source) == source
