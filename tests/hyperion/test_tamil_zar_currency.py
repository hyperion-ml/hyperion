"""Tests for Tamil rendering of explicitly identified South African rand."""

from hyperion.text_norm.tamil_number_normalizer import (
    TamilDigitsToWordsNumberNormalizer,
)


def test_tamil_explicit_zar_amounts():
    normalize = TamilDigitsToWordsNumberNormalizer()

    assert normalize("ZAR 1") == "ஒன்று தென் ஆப்ரிக்க ராண்ட்"
    assert normalize("2.50 ZAR") == (
        "இரண்டு தென் ஆப்ரிக்க ராண்ட் மற்றும் ஐம்பது சென்ட்"
    )
    assert normalize("ZAR 0.05") == (
        "பூஜ்ஜியம் தென் ஆப்ரிக்க ராண்ட் மற்றும் ஐந்து சென்ட்"
    )
    assert normalize("−ZAR 1.01") == (
        "எதிர்ம ஒன்று தென் ஆப்ரிக்க ராண்ட் மற்றும் ஒன்று சென்ட்"
    )


def test_tamil_preserves_ambiguous_rand_symbol():
    normalize = TamilDigitsToWordsNumberNormalizer()

    assert normalize("R 1.00") == "R 1.00"
