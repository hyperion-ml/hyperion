"""Regression tests for explicitly identified foreign currencies in Nepali."""

from hyperion.text_norm.nepali_number_normalizer import (
    NepaliDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.nepali_text_normalizer import NepaliTextNormalizer


def test_nepali_foreign_currency_codes_and_exact_decimal_reading():
    normalize = NepaliDigitsToWordsNumberNormalizer()
    currency_names = {
        "USD": "अमेरिकी डलर",
        "EUR": "युरोपियन युरो",
        "GBP": "पाउण्ड स्टर्लिङ",
        "CHF": "स्विस फ्राङ्क",
        "AUD": "अष्ट्रेलियाली डलर",
        "CAD": "क्यानेडियन डलर",
        "SGD": "सिंगापुर डलर",
        "JPY": "जापानी येन",
        "CNY": "चिनियाँ युआन",
        "SAR": "साउदी रियाल",
        "QAR": "कतारी रियाल",
        "THB": "थाई भाट",
        "AED": "यूएई दिराम",
        "MYR": "मलेसियाली रिङ्गित",
        "KRW": "दक्षिण कोरियाली वोन",
        "SEK": "स्विडेनी क्रोनर",
        "DKK": "डेनिस क्रोनर",
        "HKD": "हङकङ डलर",
        "KWD": "कुवेती दिनार",
        "BHD": "बहराइनी दिनार",
        "OMR": "ओमानी रियाल",
    }
    for code, name in currency_names.items():
        assert normalize(f"{code} 1") == f"एक {name}"

    examples = {
        "AED 1": "एक यूएई दिराम",
        "2 QAR": "दुई कतारी रियाल",
        "SAR 0.05": "शून्य दशमलव शून्य पाँच साउदी रियाल",
        "AED १.०५": "एक दशमलव शून्य पाँच यूएई दिराम",
        "−AED 1.50": "ऋणात्मक एक दशमलव पाँच शून्य यूएई दिराम",
        "+QAR 1": "धनात्मक एक कतारी रियाल",
        "1.25 USD": "एक दशमलव दुई पाँच अमेरिकी डलर",
        "EUR 3": "तीन युरोपियन युरो",
        "CAD 5": "पाँच क्यानेडियन डलर",
        "JPY 4": "चार जापानी येन",
        "KWD 2.005": "दुई दशमलव शून्य शून्य पाँच कुवेती दिनार",
        "BHD 0.001": "शून्य दशमलव शून्य शून्य एक बहराइनी दिनार",
        "USD 1.25e3": ("एक दशमलव दुई पाँच गुणा दसको घाताङ्क तीन अमेरिकी डलर"),
        "−AED 1.2×10^-2": (
            "ऋणात्मक एक दशमलव दुई गुणा दसको घाताङ्क ऋणात्मक दुई यूएई दिराम"
        ),
        "USD १×१०^३": "एक गुणा दसको घाताङ्क तीन अमेरिकी डलर",
        "1,23,456.20 SAR": (
            "एक लाख तेइस हजार चार सय छपन्न दशमलव दुई शून्य साउदी रियाल"
        ),
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source


def test_nepali_preserves_unsupported_or_ambiguous_currency_expressions():
    normalize = NepaliDigitsToWordsNumberNormalizer()
    for source in (
        "AED 1.234",
        "USD 1.234",
        "KWD 1.0001",
        "USD 1e3%",
        "USD 1e+",
        "JPY 1.5",
        "KRW 1.5",
        "AED 2024-01-02",
        "AED 1–2",
        "AED 1 + 2",
        "$5",
        "AED +−1",
    ):
        assert normalize(source) == source, source


def test_nepali_text_pipeline_normalizes_explicit_foreign_currency_codes():
    normalize = NepaliTextNormalizer()
    assert normalize("रकम QAR 2.50") == "रकम दुई दशमलव पाँच शून्य कतारी रियाल"
    assert normalize("मान USD 1e3") == ("मान एक गुणा दसको घाताङ्क तीन अमेरिकी डलर")
