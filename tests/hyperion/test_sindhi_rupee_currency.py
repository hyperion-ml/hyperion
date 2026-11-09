"""Regression tests for explicit country-specific rupee amounts in Sindhi."""

from hyperion.text_norm.sindhi_number_normalizer import (
    SindhiDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.sindhi_text_normalizer import SindhiTextNormalizer


def test_sindhi_rupee_integer_amounts_use_country_qualified_forms() -> None:
    normalize = SindhiDigitsToWordsNumberNormalizer()

    assert normalize("PKR 1") == "هِڪُ پاڪستاني روپيو"
    assert normalize("2 PKR") == "ٻه پاڪستاني روپيا"
    assert normalize("PKR 10") == "ڏهه پاڪستاني روپيا"
    assert normalize("10000 PKR") == "ڏھه ھزار پاڪستاني روپيا"
    assert normalize("INR 1") == "هِڪُ هندستاني روپيو"
    assert normalize("₹2") == "ٻه هندستاني روپيا"
    assert normalize("PKR 1.50") == "هِڪُ پاڪستاني روپيو پنجاهه پئسا"
    assert normalize("PKR 0.01") == "ٻڙي پاڪستاني روپيا هِڪُ پيسو"
    assert normalize("1.05 INR") == "هِڪُ هندستاني روپيو پنج پئسا"
    assert normalize("−₹2.50") == "منفي ٻه هندستاني روپيا پنجاهه پئسا"
    assert normalize("PKR 1.00") == "هِڪُ پاڪستاني روپيو"


def test_sindhi_preserves_unsupported_or_ambiguous_rupee_amounts() -> None:
    normalize = SindhiDigitsToWordsNumberNormalizer()

    for text in (
        "PKR 200",
        "PKR 2.100",
        "-PKR 200",
        "INR 1.234",
        "PKR 01.50",
        "Rs 5",
        "5 Rs.",
    ):
        assert normalize(text) == text

    assert normalize("INR +1") == "مثبت هِڪُ هندستاني روپيو"
    assert normalize("+PKR 1.50") == "مثبت هِڪُ پاڪستاني روپيو پنجاهه پئسا"


def test_sindhi_text_normalizer_handles_pkr_and_paisa_amounts() -> None:
    normalize = SindhiTextNormalizer()

    assert normalize("PKR 2") == "ٻه پاڪستاني روپيا"
    assert normalize("INR 1") == "هِڪُ هندستاني روپيو"
    assert normalize("PKR 1.50") == "هِڪُ پاڪستاني روپيو پنجاهه پئسا"
    assert normalize("PKR 2.100") == "pkr 2.100"


def test_sindhi_integer_percentages_use_sourced_finite_cardinals() -> None:
    normalize = SindhiDigitsToWordsNumberNormalizer()

    assert normalize("20%") == "ويهه في سيڪڙو"
    assert normalize("20٪") == "ويهه في سيڪڙو"
    assert normalize("15％") == "پندرنهن في سيڪڙو"
    assert normalize("20 في سيڪڙو") == "ويهه في سيڪڙو"
    assert SindhiTextNormalizer()("20%") == "ويهه في سيڪڙو"


def test_sindhi_supports_decimals_and_preserves_unsupported_percentages() -> None:
    normalize = SindhiDigitsToWordsNumberNormalizer()

    assert normalize("-20%") == "منفي ويهه في سيڪڙو"

    assert normalize("7.5%") == "ست ڏهائيءَ جي نشاني پنج في سيڪڙو"

    for text in ("200%", "020%", "20%%"):
        assert normalize(text) == text


def test_sindhi_positive_signs_use_sourced_positive_term() -> None:
    normalize = SindhiDigitsToWordsNumberNormalizer()

    assert normalize("+5") == "مثبت پنج"
    assert normalize("+7.5") == "مثبت ست ڏهائيءَ جي نشاني پنج"
    assert normalize("+20%") == "مثبت ويهه في سيڪڙو"
    assert normalize("+PKR 1.50") == ("مثبت هِڪُ پاڪستاني روپيو پنجاهه پئسا")
    assert normalize("+5 + 2") == "+5 + 2"
    assert normalize("2+3") == "2+3"

    assert SindhiTextNormalizer()("Balance +PKR 1.50") == (
        "balance مثبت هِڪُ پاڪستاني روپيو پنجاهه پئسا"
    )


def test_sindhi_scientific_notation_uses_sourced_math_terms() -> None:
    normalize = SindhiDigitsToWordsNumberNormalizer()

    assert normalize("3e4") == "ٽي ضرب ڏهه جي قوت چار"
    assert normalize("2.5e-3") == ("ٻه ڏهائيءَ جي نشاني پنج ضرب ڏهه جي قوت منفي ٽي")
    assert normalize("−1.2×10^+4") == (
        "منفي هِڪُ ڏهائيءَ جي نشاني ٻه ضرب ڏهه جي قوت مثبت چار"
    )
    assert normalize("4e5%") == "4e5%"
    assert normalize("PKR 1e3") == "PKR 1e3"
    for unsupported in ("1e", "12e3", "2e200", "3.5×10^999"):
        assert normalize(unsupported) == unsupported

    assert SindhiTextNormalizer()("3e4") == "ٽي ضرب ڏهه جي قوت چار"
