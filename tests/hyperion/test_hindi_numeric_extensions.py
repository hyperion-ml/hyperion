"""Regression tests for Hindi decimals, signs, percentages, and INR."""

from hyperion.text_norm.hindi_number_normalizer import (
    HindiDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.hindi_text_normalizer import HindiTextNormalizer


def test_hindi_decimals_negative_values_and_percentages():
    normalize = HindiDigitsToWordsNumberNormalizer()
    examples = {
        "1.5": "एक दशमलव पाँच",
        "4.35": "चार दशमलव तीन पाँच",
        "2.03": "दो दशमलव शून्य तीन",
        "−12": "माइनस बारह",
        "-1.50": "माइनस एक दशमलव पाँच शून्य",
        "50%": "पचास प्रतिशत",
        "−2.5%": "माइनस दो दशमलव पाँच प्रतिशत",
        "१,२३,४५६.७८%": ("एक लाख तेईस हज़ार चार सौ छप्पन दशमलव सात आठ प्रतिशत"),
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source
    assert HindiTextNormalizer()("राशि INR 1.5 करोड़") == (
        "राशि एक करोड़ पचास लाख रुपये"
    )

    assert HindiTextNormalizer()("वृद्धि 4.35%.") == (
        "वृद्धि चार दशमलव तीन पाँच प्रतिशत"
    )


def test_hindi_numeric_normalizer_preserves_unsupported_forms():
    normalize = HindiDigitsToWordsNumberNormalizer()
    for source in (
        "01.5",
        "1,23",
        "1,23,45",
        "2024-01-02",
        "12:30",
        "1/2",
        "₹12.345",
        "INR 1+2",
        "INR 1 - 2",
        "1+2 INR",
        "INR 1 लाख + 2",
        "₹1+2",
        "1+2 USD",
    ):
        assert normalize(source) == source
    assert normalize("+5") == "धनात्मक पाँच"
    assert normalize("1e3") == "एक गुणा दस की घात तीन"


def test_hindi_digit_ordinals_follow_cldr_and_preserve_grammatical_forms():
    normalize = HindiDigitsToWordsNumberNormalizer()
    examples = {
        "1ला": "पहला",
        "1ले": "पहले",
        "1ली": "पहली",
        "2रा": "दूसरा",
        "2रे": "दूसरे",
        "2री": "दूसरी",
        "3रा": "तीसरा",
        "4था": "चौथा",
        "4थे": "चौथे",
        "4थी": "चौथी",
        "6ठा": "छठा",
        "5वाँ": "पाँचवाँ",
        "5वें": "पाँचवें",
        "5वीँ": "पाँचवी",
        "11वाँ": "ग्यारहवाँ",
        "21वाँ": "इक्कीसवाँ",
        "21वें": "इक्कीसवें",
        "21वीँ": "इक्कीसवीँ",
        "१ला": "पहला",
        "1,00,000वीँ": "एक लाखवीँ",
        "100वें": "एक सौवें",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    for unsupported in ("1वाँ", "1रा", "2ला", "5ला", "1.5वाँ", "01वाँ"):
        assert normalize(unsupported) == unsupported

    assert HindiTextNormalizer()("यह 21वाँ अध्याय है।") == "यह इक्कीसवाँ अध्याय है"
    assert HindiTextNormalizer()("1ली मंज़िल") == "पहली मंज़िल"
    assert HindiTextNormalizer()("1रा स्थान") == "1रा स्थान"


def test_hindi_scientific_notation_and_explicit_currency_compositions():
    normalize = HindiDigitsToWordsNumberNormalizer()
    # NCERT Class VIII mathematics gives 5.9 × 10^3 and explains negative
    # powers of ten; these expected component readings are independent of the
    # implementation. Currency units come from the documented local profiles.
    examples = {
        "5.9 × 10^3": "पाँच दशमलव नौ गुणा दस की घात तीन",
        "2.8e-10": "दो दशमलव आठ गुणा दस की घात ऋणात्मक दस",
        "2×10⁻³": "दो गुणा दस की घात ऋणात्मक तीन",
        "INR 1e3": "एक गुणा दस की घात तीन रुपये",
        "1e3 NPR": "एक गुणा दस की घात तीन नेपाली रुपये",
        "₹1.5×10^-2": "एक दशमलव पाँच गुणा दस की घात ऋणात्मक दो रुपये",
        "₹१.५×१०^-२": "एक दशमलव पाँच गुणा दस की घात ऋणात्मक दो रुपये",
        "−US$2×10^+3": ("माइनस दो गुणा दस की घात धनात्मक तीन अमेरिकी डॉलर"),
        "+FJD 1.2E3": "धनात्मक एक दशमलव दो गुणा दस की घात तीन फ़िजी डॉलर",
        "CAD 1e3": "एक गुणा दस की घात तीन कनाडाई डॉलर",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    for unsupported in (
        "USD 01e3",
        "USD 1e3%",
        "$1e3",
        "−INR -1e3",
    ):
        assert normalize(unsupported) == unsupported, unsupported

    assert HindiTextNormalizer()("राशि INR 1e3") == ("राशि एक गुणा दस की घात तीन रुपये")
    assert HindiTextNormalizer()("राशि ₹1.5×10^-2") == (
        "राशि एक दशमलव पाँच गुणा दस की घात ऋणात्मक दो रुपये"
    )


def test_hindi_inr_sign_and_existing_currency_conversion_remain_supported():
    normalize = HindiDigitsToWordsNumberNormalizer()
    assert normalize("−₹2.25") == "माइनस दो रुपये पच्चीस पैसे"
    assert normalize("₹1,23,456.78") == (
        "एक लाख तेईस हज़ार चार सौ छप्पन रुपये अठहत्तर पैसे"
    )


def test_hindi_explicit_scaled_rupee_amounts():
    normalize = HindiDigitsToWordsNumberNormalizer()
    examples = {
        "₹5 लाख": "पाँच लाख रुपये",
        "INR 1.5 करोड़": "एक करोड़ पचास लाख रुपये",
        "−NPR 2.25 लाख": "माइनस दो लाख पच्चीस हज़ार नेपाली रुपये",
        "3 लाख NPR": "तीन लाख नेपाली रुपये",
        "₹0.0001 लाख": "₹0.0001 लाख",
        "INR 1.234 लाख": "INR 1.234 लाख",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source


def test_hindi_explicit_usd_amounts_and_ambiguous_dollar_symbol():
    normalize = HindiDigitsToWordsNumberNormalizer()
    assert normalize("USD 1") == "एक अमेरिकी डॉलर"
    assert normalize("2.50 USD") == "दो अमेरिकी डॉलर पचास सेंट"
    assert normalize("−US$0.25") == "माइनस शून्य अमेरिकी डॉलर पच्चीस सेंट"
    assert normalize("FJD 1.05") == "एक फ़िजी डॉलर पाँच सेंट"
    assert normalize("2 FJ$") == "दो फ़िजी डॉलर"
    assert normalize("$12") == "$12"
    assert normalize("FJD 12.50") == "बारह फ़िजी डॉलर पचास सेंट"
    assert normalize("USD 1.234") == "USD 1.234"
    assert HindiTextNormalizer()("राशि USD 2.50") == ("राशि दो अमेरिकी डॉलर पचास सेंट")
