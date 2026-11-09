"""Welsh ordinal abbreviations and their system-specific readings."""

from hyperion.text_norm.welsh_number_normalizer import (
    WelshDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.welsh_text_normalizer import WelshTextNormalizer


def test_welsh_ordinals_use_configured_number_system():
    decimal = WelshDigitsToWordsNumberNormalizer()
    vigesimal = WelshDigitsToWordsNumberNormalizer(system="vigesimal")
    assert decimal("1af 2il 3ydd 4ydd 5ed 6ed 7fed 8fed 9fed 10fed") == (
        "cyntaf ail trydydd pedwerydd pumed chweched seithfed wythfed nawfed degfed"
    )
    assert decimal("11eg 12fed 13ydd 14ydd 15ed 16eg 17fed 18fed 19fed") == (
        "un deg unfed un deg eilfed un deg trydydd un deg pedwerydd "
        "un deg pumed un deg chweched un deg seithfed un deg wythfed "
        "un deg nawfed"
    )
    assert decimal(
        "20fed 21ain 22ain 23ydd 24ydd 25ed 26ed 27fed 28fed 29fed 30fed 31fed"
    ) == (
        "dau ddegfed dau ddeg unfed dau ddeg eilfed dauddeg trydydd "
        "dau ddeg pedwerydd dau ddeg pumed dau ddeg chweched "
        "dau ddeg seithfed dau ddeg wythfed dau ddeg nawfed "
        "tri degfed tri deg unfed"
    )
    assert vigesimal("11fed 13eg 16eg 20fed 21fed 23ain 31ain") == (
        "unfed ar ddeg trydydd ar ddeg unfed ar bymtheg ugeinfed "
        "unfed ar hugain trydydd ar hugain unfed ar ddeg ar hugain"
    )


def test_welsh_ordinal_gender_variants_are_canonicalized():
    masculine = WelshDigitsToWordsNumberNormalizer()
    feminine = WelshDigitsToWordsNumberNormalizer(gender="fem")
    assert masculine("3edd 4edd 13edd 23edd") == (
        "trydydd pedwerydd un deg trydydd dauddeg trydydd"
    )
    assert feminine("3ydd 4ydd 13ydd 23ydd") == (
        "trydedd pedwaredd un deg trydedd dauddeg trydedd"
    )


def test_welsh_ordinal_text_pipeline_preserves_unknown_forms():
    normalize = WelshTextNormalizer()
    assert normalize("y 1af a'r 2il") == "y cyntaf a r ail"
    assert normalize("21ain") == normalize("21fed")
    for unsupported in ("0fed", "3fed", "16ed", "23fed", "32ain", "1af2"):
        assert normalize(unsupported) == unsupported
