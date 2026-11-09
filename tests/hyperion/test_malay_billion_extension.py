"""Tests for Malay short-scale billion cardinal support."""

from hyperion.text_norm.malay_number_normalizer import (
    MalayDigitsToWordsNumberNormalizer,
    MalayWordToDigitsNumberNormalizer,
)


def test_malay_digit_to_words_supports_billion_scale_and_upper_bound():
    normalizer = MalayDigitsToWordsNumberNormalizer()
    assert normalizer("1000000000") == "satu bilion"
    assert normalizer("1234567890") == (
        "satu bilion dua ratus tiga puluh empat juta lima ratus enam puluh "
        "tujuh ribu lapan ratus sembilan puluh"
    )
    upper_bound = (
        "sembilan ratus sembilan puluh sembilan bilion "
        "sembilan ratus sembilan puluh sembilan juta "
        "sembilan ratus sembilan puluh sembilan ribu "
        "sembilan ratus sembilan puluh sembilan"
    )
    assert normalizer("999999999999") == upper_bound
    assert MalayWordToDigitsNumberNormalizer()(upper_bound) == "999999999999"
    assert normalizer("1000000000000") == "1000000000000"


def test_malay_word_parser_accepts_sourced_billion_scale_compositions():
    normalizer = MalayWordToDigitsNumberNormalizer()
    assert normalizer("satu bilion") == "1000000000"
    assert normalizer("enam bilion seratus juta") == "6100000000"
