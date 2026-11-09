"""Regression tests for scaled Philippine-peso amounts in Tagalog."""

from hyperion.text_norm.tagalog_number_normalizer import (
    TagalogDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.tagalog_text_normalizer import TagalogTextNormalizer


def test_tagalog_scaled_peso_amounts_use_exact_scale_values():
    normalize = TagalogDigitsToWordsNumberNormalizer()
    cases = {
        "₱1 milyon": "isang milyong piso",
        "₱1.5 milyon": "isang milyon limang daang libong piso",
        "+₱1.5 milyon": "positibong isang milyon limang daang libong piso",
        "₱１.５ milyon": "isang milyon limang daang libong piso",
        "PHP 2 milyong": "dalawang milyong piso",
        "₱1.25 milyon": "isang milyon dalawang daan at limampung libong piso",
        "₱0.000001 milyon": "piso",
        "₱1.00000001 milyon": "isang milyong piso at isang sentimo",
        "₱1.00000000001 bilyon": "isang bilyong piso at isang sentimo",
        "−₱1.0000001 milyon": ("negatibong isang milyong piso at sampung sentimo"),
        "PHP 1.5 bilyon": "isang bilyon limang daang milyong piso",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source


def test_tagalog_scaled_peso_preserves_malformed_or_inexact_amounts():
    normalize = TagalogDigitsToWordsNumberNormalizer()
    for source in (
        "₱01 milyon",
        "₱1,5 milyon",  # Comma is a grouping mark in Tagalog notation.
        "₱1.5 million",  # English scale wording is not rendered as Tagalog.
        "₱1.234567891 milyon",  # Not an exact cent amount.
        "₱1,000 milyon",  # Grouped scale coefficients are not supported yet.
        "₱1000 bilyon",  # Exceeds the renderer's cardinal range.
        "₱+1 milyon",
    ):
        assert normalize(source) == source, source


def test_tagalog_scaled_peso_amount_integrates_with_text_normalizer():
    normalize = TagalogTextNormalizer()
    assert normalize("Halaga: ₱1.5 milyon.") == (
        "halaga isang milyon limang daang libong piso"
    )
