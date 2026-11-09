"""Independently attested Shona decimal percentage phrases.

VOA Shona reports 18.4%, 5.4%, 3.5%, and 4.5% with the corresponding
``zvikamu ... nezviga ... kubva muzana`` constructions:
https://www.voashona.com/a/7289118.html
"""

from hyperion.text_norm.shona_number_normalizer import (
    ShonaDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.shona_text_normalizer import ShonaTextNormalizer


def test_shona_renders_independently_attested_decimal_percentages() -> None:
    normalize = ShonaDigitsToWordsNumberNormalizer()
    examples = {
        "18.4%": "zvikamu gumi nesere nezviga zvina kubva muzana",
        "5.4%": "zvikamu zvishanu nezviga zvina kubva muzana",
        "3.5%": "zvikamu zvitatu nezviga zvishanu kubva muzana",
        "4.5%": "zvikamu zvina nezviga zvishanu kubva muzana",
    }
    for digits, words in examples.items():
        assert normalize(digits) == words

    assert ShonaTextNormalizer()("Mutengo wakakwira ne18.4%.") == (
        "mutengo wakakwira nezvikamu gumi nesere nezviga zvina kubva muzana"
    )


def test_shona_preserves_unattested_decimal_percentages() -> None:
    normalize = ShonaDigitsToWordsNumberNormalizer()
    for expression in ("18.3%", "5.5%", "1.5%", "18,4%", "18.40%"):
        assert normalize(expression) == expression

    assert normalize("−18.4%") == (
        "mainasi zvikamu gumi nesere nezviga zvina kubva muzana"
    )
