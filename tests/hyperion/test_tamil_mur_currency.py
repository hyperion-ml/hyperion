"""Tests for Tamil rendering of explicitly identified Mauritian rupees.

The Bank of Mauritius' government financial-services guide identifies MUR and
its 100-cent subdivision. CLDR 48 gives the Tamil currency names
``மொரீஷியன் ருபீ`` and ``மொரீஷியன் ருபீக்கள்``; Cambridge's English–Tamil
dictionary lists ``சென்ட்`` as a translation of monetary ``cent``.
"""

from hyperion.text_norm.tamil_number_normalizer import (
    TamilDigitsToWordsNumberNormalizer,
)


def test_tamil_explicit_mur_amounts():
    normalize = TamilDigitsToWordsNumberNormalizer()

    assert normalize("MUR 1") == "ஒன்று மொரீஷியன் ருபீ"
    assert normalize("2.50 MUR") == "இரண்டு மொரீஷியன் ருபீக்கள் மற்றும் ஐம்பது சென்ட்"
    assert normalize("MUR 0.05") == (
        "பூஜ்ஜியம் மொரீஷியன் ருபீக்கள் மற்றும் ஐந்து சென்ட்"
    )
    assert normalize("−MUR 1.01") == (
        "எதிர்ம ஒன்று மொரீஷியன் ருபீ மற்றும் ஒன்று சென்ட்"
    )


def test_tamil_does_not_guess_mauritian_currency_from_ambiguous_rs_symbol():
    normalize = TamilDigitsToWordsNumberNormalizer()

    assert normalize("Rs 1.00") == "Rs 1.00"
    assert normalize("MUR 1.005") == "MUR 1.005"
