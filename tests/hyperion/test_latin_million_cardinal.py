"""Classical Latin's explicitly sourced one-million cardinal expression."""

from hyperion.text_norm.latin_number_normalizer import (
    LatinDigitsToWordsNumberNormalizer,
    LatinWordToDigitsNumberNormalizer,
)


def test_latin_one_million_uses_numeral_adverb_composition() -> None:
    to_words = LatinDigitsToWordsNumberNormalizer()
    to_digits = LatinWordToDigitsNumberNormalizer()

    assert to_words("1000000") == "decies centena milia"
    assert to_words("-1000000") == "minus decies centena milia"
    assert to_digits("decies centena milia") == "1000000"
