"""Tagalog rendering for regionally used currencies."""

from hyperion.text_norm.tagalog_number_normalizer import (
    TagalogDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.tagalog_text_normalizer import TagalogTextNormalizer


def test_tagalog_aed_amounts_render_dirhams_and_fils_exactly():
    normalize = TagalogDigitsToWordsNumberNormalizer()
    cases = {
        "AED 1": "isang UAE dirham",
        "د.إ 2.50": "dalawang UAE dirham at limampung fils",
        "1.01 AED": "isang UAE dirham at isang fils",
        "AED 0.50": "serong UAE dirham at limampung fils",
        "-AED 1.25": "negatibong isang UAE dirham at dalawampu't limang fils",
        "+AED 1": "positibong isang UAE dirham",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source


def test_tagalog_sar_amounts_render_riyals_and_halalas_exactly():
    normalize = TagalogDigitsToWordsNumberNormalizer()
    cases = {
        "SAR 1": "isang riyal ng Saudi Arabia",
        "SAR 2.50": "dalawang riyal ng Saudi Arabia at limampung halalas",
        "0.01 SAR": "serong riyal ng Saudi Arabia at isang halala",
        "-SAR 1.25": (
            "negatibong isang riyal ng Saudi Arabia at dalawampu't limang halalas"
        ),
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source


def test_tagalog_regional_currencies_preserve_unsupported_forms_atomically():
    normalize = TagalogDigitsToWordsNumberNormalizer()
    for source in (
        "AED 1.234",
        "د.إ 1.234",
        "SAR 1.234",
        "AED 01.00",
        "SAR 1,50",
        "AED 1e3",
    ):
        assert normalize(source) == source, source


def test_tagalog_regional_currency_symbols_survive_text_normalization():
    normalize = TagalogTextNormalizer()

    assert normalize("Halaga: د.إ 2.50.") == (
        "halaga dalawang UAE dirham at limampung fils"
    )
    assert normalize("Halaga: SAR 1.01.") == (
        "halaga isang riyal ng Saudi Arabia at isang halala"
    )
