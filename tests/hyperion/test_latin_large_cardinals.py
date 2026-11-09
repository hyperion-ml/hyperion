"""Tests for explicitly attested large Classical Latin cardinals."""

from hyperion.text_norm.latin_number_normalizer import (
    LatinDigitsToWordsNumberNormalizer,
    LatinWordToDigitsNumberNormalizer,
)


def test_large_source_examples_have_canonical_digit_to_word_forms():
    normalizer = LatinDigitsToWordsNumberNormalizer()

    assert normalizer("3300000") == "ter triciens centena milia"
    assert normalizer("2700000000") == "vicies septies milies centena milia"


def test_attested_conjunction_variants_canonicalize_to_digits():
    normalizer = LatinWordToDigitsNumberNormalizer()

    assert normalizer("ter et triciens centena milia") == "3300000"
    assert normalizer("vicies ac septies milies centena milia") == "2700000000"


def test_canonical_large_forms_round_trip_through_text_normalizer_pair():
    words = LatinDigitsToWordsNumberNormalizer()
    digits = LatinWordToDigitsNumberNormalizer()

    for value in (3_300_000, 2_700_000_000):
        assert digits(words(str(value))) == str(value)


def test_only_documented_large_values_are_supported():
    normalizer = LatinDigitsToWordsNumberNormalizer()

    assert normalizer("1000000") == "1000000"
    assert normalizer("3000001") == "3000001"
    assert normalizer("-3300000") == "minus ter triciens centena milia"
