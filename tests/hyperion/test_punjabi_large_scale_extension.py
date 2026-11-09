"""Tests for Punjabi arab and kharab cardinal scales."""

from hyperion.text_norm.punjabi_number_normalizer import (
    PunjabiDigitsToWordsNumberNormalizer,
    PunjabiWordToDigitsNumberNormalizer,
)


def test_punjabi_digit_expansion_uses_sourced_arab_and_kharab_scales():
    normalizer = PunjabiDigitsToWordsNumberNormalizer()
    assert normalizer("1000000000") == "ਅਰਬ"
    assert normalizer("100000000000") == "ਖਰਬ"
    assert normalizer("2123456789") == (
        "ਦੋ ਅਰਬ ਬਾਰਾਂ ਕਰੋੜ ਚੌਂਤੀ ਲੱਖ ਛਪੰਜਾ ਹਜ਼ਾਰ ਸੱਤ ਸੌ ਉਣਾਨਵੇਂ"
    )


def test_punjabi_arab_and_kharab_render_in_configured_shahmukhi_script():
    normalizer = PunjabiDigitsToWordsNumberNormalizer(script="shahmukhi")
    assert normalizer("1000000000 100000000000") == "ارب کھرب"


def test_punjabi_large_scale_parser_and_renderer_share_the_upper_bound():
    value = "999999999999"
    gurmukhi = PunjabiDigitsToWordsNumberNormalizer()(value)
    shahmukhi = PunjabiDigitsToWordsNumberNormalizer(script="shahmukhi")(value)
    assert gurmukhi == (
        "ਨੌਂ ਖਰਬ ਨੜਿੰਨਵੇਂ ਅਰਬ ਨੜਿੰਨਵੇਂ ਕਰੋੜ ਨੜਿੰਨਵੇਂ ਲੱਖ "
        "ਨੜਿੰਨਵੇਂ ਹਜ਼ਾਰ ਨੌਂ ਸੌ ਨੜਿੰਨਵੇਂ"
    )
    assert shahmukhi == (
        "نَوں کھرب نڑِنّویں ارب نڑِنّویں کروڑ نڑِنّویں لکھ "
        "نڑِنّویں ہزار نَوں سَو نڑِنّویں"
    )
    assert PunjabiWordToDigitsNumberNormalizer()(gurmukhi) == value
    assert PunjabiWordToDigitsNumberNormalizer(script="shahmukhi")(shahmukhi) == value
    assert PunjabiDigitsToWordsNumberNormalizer()("1000000000000") == "1000000000000"
