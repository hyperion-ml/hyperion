"""Pashto scientific readings documented in mathematics sources."""

from hyperion.text_norm.pashto_number_normalizer import (
    PashtoDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.pashto_text_normalizer import PashtoTextNormalizer


def test_pashto_scientific_examples_from_science_text() -> None:
    normalize = PashtoDigitsToWordsNumberNormalizer()
    assert normalize("5×10^25") == "پنځه ضرب د لس په طاقت پنځهٔ ویشت"
    assert normalize("6,022×10^23") == (
        "شپږ عشاریه صفر دوه دوه ضرب د لس په طاقت در ویشت"
    )
    assert normalize("۵×۱۰^۲۵") == "پنځه ضرب د لس په طاقت پنځهٔ ویشت"


def test_pashto_scientific_notation_preserves_signs_and_does_not_evaluate() -> None:
    normalize = PashtoDigitsToWordsNumberNormalizer()
    assert normalize("-3.8×10^-26") == (
        "منفي درې عشاریه اته ضرب د لس په طاقت منفي شپږ ویشت"
    )
    assert normalize("+1E3") == "مثبت يو ضرب د لس په طاقت درې"
    assert normalize("1E+3") == "يو ضرب د لس په طاقت مثبت درې"
    assert normalize("1,20×10**-3") == ("يو عشاریه دوه صفر ضرب د لس په طاقت منفي درې")


def test_pashto_scientific_notation_preserves_unsupported_literals() -> None:
    normalize = PashtoDigitsToWordsNumberNormalizer()
    for text in (
        "01e3",
        "10e3",
        "1e1000000000001",
        "1.1234567890123456789e2",
        "1e",
        "2×10^",
        "2024-01-02",
    ):
        assert normalize(text) == text


def test_pashto_text_normalizer_expands_scientific_notation() -> None:
    assert PashtoTextNormalizer()("5×10^25 atoms") == (
        "پنځه ضرب د لس په طاقت پنځهٔ ویشت atoms"
    )
