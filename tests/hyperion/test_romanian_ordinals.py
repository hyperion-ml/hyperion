"""Tests for Romanian numeric ordinal notation."""

from hyperion.text_norm.romanian_number_normalizer import (
    RomanianDigitsToWordsNumberNormalizer,
)


def test_romanian_numeric_ordinals_through_twentieth():
    normalize = RomanianDigitsToWordsNumberNormalizer()
    examples = {
        "al 2-lea": "al doilea",
        "a 2-a": "a doua",
        "al 3-lea": "al treilea",
        "a 3-a": "a treia",
        "al 4-lea": "al patrulea",
        "a 5-a": "a cincea",
        "al 6-lea": "al șaselea",
        "a 7-a": "a șaptea",
        "al 8-lea": "al optulea",
        "a 9-a": "a noua",
        "al 10-lea": "al zecelea",
        "a 11-a": "a unsprezecea",
        "al 12-lea": "al doisprezecelea",
        "a 13-a": "a treisprezecea",
        "al 14-lea": "al paisprezecelea",
        "a 15-a": "a cincisprezecea",
        "al 16-lea": "al șaisprezecelea",
        "a 17-a": "a șaptesprezecea",
        "al 18-lea": "al optsprezecelea",
        "a 19-a": "a nouăsprezecea",
        "al 20-lea": "al douăzecilea",
        "a 20-a": "a douăzecea",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected

    assert normalize("capitolul al 3-lea") == "capitolul al treilea"


def test_romanian_ordinals_preserve_malformed_or_unsupported_notation():
    normalize = RomanianDigitsToWordsNumberNormalizer()
    for source in (
        "al 1-lea",  # One has suppletive forms: primul/prima.
        "al 21-lea",
        "al 100-lea",
        "al 02-lea",
        "a 2-lea",
        "al 2-a",
        "2-lea",
        "2-a",
    ):
        assert normalize(source) == source
