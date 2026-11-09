"""Regression tests for Sinhala scientific-notation rupee amounts."""

import pytest

from hyperion.text_norm.sinhala_number_normalizer import (
    SinhalaDigitsToWordsNumberNormalizer,
)


@pytest.fixture
def normalizer():
    return SinhalaDigitsToWordsNumberNormalizer()


@pytest.mark.parametrize(
    "text, expected",
    [
        (
            "LKR 1e3",
            "රුපියල් එක ගුණ කළ දහයේ බලය තුන",
        ),
        (
            "1e3 LKR",
            "රුපියල් එක ගුණ කළ දහයේ බලය තුන",
        ),
        (
            "LKR 1.20e-3",
            "රුපියල් එක දශම දෙක බිංදුව ගුණ කළ දහයේ බලය ඍණ තුන",
        ),
        (
            "-LKR 2e3",
            "ඍණ රුපියල් දෙක ගුණ කළ දහයේ බලය තුන",
        ),
        (
            "LKR -2e3",
            "ඍණ රුපියල් දෙක ගුණ කළ දහයේ බලය තුන",
        ),
        (
            "රු. 3×10^2",
            "රුපියල් තුන ගුණ කළ දහයේ බලය දෙක",
        ),
    ],
)
def test_scientific_lkr_forms(normalizer, text, expected):
    assert normalizer(text) == expected


@pytest.mark.parametrize("text", ["LKR 1e", "LKR 10e3", "LKR -+2e3"])
def test_unsupported_scientific_lkr_is_preserved(normalizer, text):
    assert normalizer(text) == text
