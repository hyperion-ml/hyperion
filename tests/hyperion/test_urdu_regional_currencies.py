"""Urdu rendering of explicitly identified Gulf regional currencies.

CLDR supplies the Urdu major-unit names. Central-bank legislation establishes
the subunit factors; the Saudi source also provides an Urdu amount example.
"""

from hyperion.text_norm.urdu_number_normalizer import (
    UrduDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.urdu_text_normalizer import UrduTextNormalizer


def test_urdu_spells_sar_qar_and_omr_amounts() -> None:
    examples = {
        "SAR 1": "ایک سعودی ریال",
        "SAR 1.50": "ایک سعودی ریال اور پچاس ہللہ",
        "+SAR 1.50": "مثبت ایک سعودی ریال اور پچاس ہللہ",
        "−SAR 0.01": "منفی صفر سعودی ریال اور ایک ہللہ",
        "QAR 2.25": "دو قطری ریال اور پچیس درہم",
        "+QAR 2.25": "مثبت دو قطری ریال اور پچیس درہم",
        "QAR 1.5": "ایک قطری ریال اور پچاس درہم",
        "OMR 1.005": "ایک عمانی ریال اور پانچ بیسا",
        "OMR 1.050": "ایک عمانی ریال اور پچاس بیسا",
        "OMR 1.000": "ایک عمانی ریال",
        "+OMR 1.005": "مثبت ایک عمانی ریال اور پانچ بیسا",
        "OMR ۲٫۰۰۵": "دو عمانی ریال اور پانچ بیسا",
        "AFN 1": "ایک افغان افغانی",
        "AFN 2.50": "دو افغان افغانی اور پچاس پول",
        "−AFN 0.01": "منفی صفر افغان افغانی اور ایک پول",
        "USD 1": "ایک امریکی ڈالر",
        "USD 1.50": "ایک امریکی ڈالر اور پچاس سینٹ",
        "+USD 1.05": "مثبت ایک امریکی ڈالر اور پانچ سینٹ",
        "USD 0.01": "صفر امریکی ڈالر اور ایک سینٹ",
        "KWD 1": "ایک کویتی دینار",
        "KWD 1.125": "ایک کویتی دینار اور ایک سو پچیس فلس",
        "−KWD 0.005": "منفی صفر کویتی دینار اور پانچ فلس",
        "BHD 1": "ایک بحرینی دینار",
        "BHD 1.005": "ایک بحرینی دینار اور پانچ فلس",
        "−BHD 0.001": "منفی صفر بحرینی دینار اور ایک فلس",
        "BHD 2.500": "دو بحرینی دینار اور پانچ سو فلس",
        "GBP 1": "ایک برطانوی پاؤنڈ",
        "GBP 1.50": "ایک برطانوی پاؤنڈ اور پچاس پنس",
        "GBP 0.01": "صفر برطانوی پاؤنڈ اور ایک پنس",
        "−GBP 2.05": "منفی دو برطانوی پاؤنڈ اور پانچ پنس",
        "CAD 1.25": "ایک کینیڈین ڈالر اور پچیس سینٹ",
        "CA$ 1.25": "ایک کینیڈین ڈالر اور پچیس سینٹ",
        "−CAD 0.01": "منفی صفر کینیڈین ڈالر اور ایک سینٹ",
        "AUD 2.5": "دو آسٹریلین ڈالر اور پچاس سینٹ",
        "A$2.50": "دو آسٹریلین ڈالر اور پچاس سینٹ",
    }
    normalize = UrduDigitsToWordsNumberNormalizer()
    for source, expected in examples.items():
        assert normalize(source) == expected
        assert UrduTextNormalizer()(source) == expected
    assert UrduTextNormalizer()("KWD 0.005") == "صفر کویتی دینار اور پانچ فلس"
    assert UrduTextNormalizer()("GBP 1.50") == "ایک برطانوی پاؤنڈ اور پچاس پنس"


def test_urdu_preserves_malformed_or_unsupported_regional_amounts() -> None:
    normalize = UrduDigitsToWordsNumberNormalizer()
    for source in (
        "SAR 1.005",
        "QAR 1.005",
        "OMR 1.0005",
        "AFN 1.005",
        "USD 1.005",
        "KWD 1.0005",
        "BHD 1.0005",
        "GBP 1.005",
        "CAD 1.005",
        "AUD 1.005",
        "CA$ 1.005",
        "A$ 1.005",
        "SAR 01.50",
        "QAR 1,50",
        "QAR 1e3",
        "$1.50",
        "£1.50",
    ):
        assert normalize(source) == source
