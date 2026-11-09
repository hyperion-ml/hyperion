"""Independently sourced Bengali decimal, sign, percent, and exponent examples."""

from hyperion.text_norm.bengali_number_normalizer import (
    BengaliDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.bengali_text_normalizer import BengaliTextNormalizer
from hyperion.text_norm.text_normalizer_factory import TextNormalizerFactory


def test_bengali_decimal_examples_from_tripura_scert_class_six():
    normalize = BengaliDigitsToWordsNumberNormalizer()
    assert normalize("7.2") == "সাত দশমিক দুই"
    assert normalize("0.86") == "শূন্য দশমিক আট ছয়"
    assert normalize("10.023") == "দশ দশমিক শূন্য দুই তিন"
    assert normalize("123.405") == "একশো তেইশ দশমিক চার শূন্য পাঁচ"


def test_bengali_decimal_precision_sign_and_percent():
    normalize = BengaliDigitsToWordsNumberNormalizer()
    assert normalize("০.০৩") == "শূন্য দশমিক শূন্য তিন"
    assert normalize("-7.20") == "ঋণাত্মক সাত দশমিক দুই শূন্য"
    assert normalize("25%") == "পঁচিশ শতাংশ"
    assert normalize("-৫০.০৫%") == "ঋণাত্মক পঞ্চাশ দশমিক শূন্য পাঁচ শতাংশ"


def test_bengali_explicit_inr_and_bdt_currency_amounts():
    normalize = BengaliDigitsToWordsNumberNormalizer(currency_locale="ben-BD")
    assert normalize("৳1.50") == "এক বাংলাদেশী টাকা পঞ্চাশ পয়সা"
    assert normalize("BDT 0.05") == "শূন্য বাংলাদেশী টাকা পাঁচ পয়সা"
    assert normalize("₹0.01") == "শূন্য ভারতীয় রুপি এক পয়সা"
    assert normalize("₹১,০০,০০০.০৫") == "এক লাখ ভারতীয় রুপি পাঁচ পয়সা"
    assert normalize("INR 1") == "এক ভারতীয় রুপি"
    assert normalize("BDT 1") == "এক বাংলাদেশী টাকা"
    india_normalize = BengaliDigitsToWordsNumberNormalizer(currency_locale="ben-IN")
    assert india_normalize("৳1.50") == "এক বাংলাদেশী টাকা পঞ্চাশ পয়সা"
    assert normalize("BDT 1,00,00,00,000") == "একশো কোটি বাংলাদেশী টাকা"
    assert normalize("BDT 9,99,99,99,99,999") == (
        "নিরানব্বই হাজার নয়শো নিরানব্বই কোটি নিরানব্বই লাখ "
        "নিরানব্বই হাজার নয়শো নিরানব্বই বাংলাদেশী টাকা"
    )
    assert normalize("BDT 10,00,00,00,00,000") == ("BDT 10,00,00,00,00,000")
    assert normalize("−INR 1.50") == "ঋণাত্মক এক ভারতীয় রুপি পঞ্চাশ পয়সা"
    assert normalize("BDT 1.234") == "BDT 1.234"
    # The symbol is specifically the Bangladesh taka sign; it needs no locale.
    assert BengaliDigitsToWordsNumberNormalizer()("৳1.50") == (
        "এক বাংলাদেশী টাকা পঞ্চাশ পয়সা"
    )
    assert normalize("₹1.50") == "এক ভারতীয় রুপি পঞ্চাশ পয়সা"


def test_bengali_explicit_usd_amounts():
    normalize = BengaliDigitsToWordsNumberNormalizer()
    assert normalize("USD 1") == "এক মার্কিন ডলার"
    assert normalize("US$ 1.50") == "এক মার্কিন ডলার পঞ্চাশ সেন্ট"
    assert normalize("USD 0.05") == "শূন্য মার্কিন ডলার পাঁচ সেন্ট"
    assert normalize("−USD 2.01") == "ঋণাত্মক দুই মার্কিন ডলার এক সেন্ট"
    assert BengaliTextNormalizer()("দাম US$1.50") == (
        "দাম এক মার্কিন ডলার পঞ্চাশ সেন্ট"
    )
    # The unqualified dollar sign identifies no single currency.
    assert normalize("$1.50") == "$1.50"
    assert normalize("USD 1.005") == "USD 1.005"


def test_bengali_explicit_diaspora_currency_codes_and_qualified_symbols():
    normalize = BengaliDigitsToWordsNumberNormalizer()
    expected = {
        "CAD 1.25": "এক কানাডিয়ান ডলার পঁচিশ সেন্ট",
        "CA$ 0.05": "শূন্য কানাডিয়ান ডলার পাঁচ সেন্ট",
        "AUD 2.50": "দুই অস্ট্রেলিয়ান ডলার পঞ্চাশ সেন্ট",
        "A$ 1": "এক অস্ট্রেলিয়ান ডলার",
        "GBP 1.01": "এক ব্রিটিশ পাউন্ড এক পেনি",
        "EUR 0.50": "শূন্য ইউরো পঞ্চাশ সেন্ট",
        "−GBP 2.50": "ঋণাত্মক দুই ব্রিটিশ পাউন্ড পঞ্চাশ পেন্স",
    }
    for source, normalized in expected.items():
        assert normalize(source) == normalized
    assert normalize("£1.50") == "£1.50"  # Locale-free pound is ambiguous.
    assert normalize("$1.50") == "$1.50"  # Locale-free dollar is ambiguous.
    assert BengaliTextNormalizer()("দাম CA$ 1.25") == (
        "দাম এক কানাডিয়ান ডলার পঁচিশ সেন্ট"
    )


def test_bengali_keeps_ambiguous_or_unsupported_numeric_syntax():
    normalize = BengaliDigitsToWordsNumberNormalizer()
    assert normalize("01.5") == "01.5"
    assert normalize("1,234") == "1,234"
    assert normalize("2024-01-02") == "2024-01-02"


def test_bengali_scientific_notation_uses_sourced_power_of_ten_language():
    normalize = BengaliDigitsToWordsNumberNormalizer()
    # Tripura SCERT gives 150,000,000,000 = 1.5×10^11 and
    # 0.000007 = 7×10^-6 in its Bengali class-eight mathematics workbook.
    assert normalize("1.5×10^11") == "এক দশমিক পাঁচ গুণ দশের এগারো ঘাত"
    assert normalize("১.৫×১০^১১") == "এক দশমিক পাঁচ গুণ দশের এগারো ঘাত"
    assert normalize("7×10^-6") == "সাত গুণ দশের ঋণাত্মক ছয় ঘাত"
    assert normalize("-2.05e+3") == (
        "ঋণাত্মক দুই দশমিক শূন্য পাঁচ গুণ দশের ধনাত্মক তিন ঘাত"
    )
    assert normalize("১.০৫e−৩") == ("এক দশমিক শূন্য পাঁচ গুণ দশের ঋণাত্মক তিন ঘাত")

    for unsupported in (
        "5e",
        "1.2e3.4",
        "1e9999999999999",
        "1.5×11^3",
        "BDT 1e3",
    ):
        assert normalize(unsupported) == unsupported


def test_bengali_text_normalizer_keeps_supported_numeric_expressions_available():
    normalize = BengaliTextNormalizer()
    assert normalize("বৃদ্ধি 7.2% হয়েছে।") == "বৃদ্ধি সাত দশমিক দুই শতাংশ হয়েছে"
    assert normalize("দাম ৳1.50।") == "দাম এক বাংলাদেশী টাকা পঞ্চাশ পয়সা"
    assert normalize("মাত্রা 1.5×10^11") == ("মাত্রা এক দশমিক পাঁচ গুণ দশের এগারো ঘাত")


def test_bengali_currency_locale_flows_through_factory():
    india = TextNormalizerFactory.create("ben", dialect="ben-IN")
    bangladesh = TextNormalizerFactory.create("ben", dialect="ben-BD")
    assert india("মূল্য ৳1.50।") == "মূল্য এক বাংলাদেশী টাকা পঞ্চাশ পয়সা"
    assert bangladesh("মূল্য ৳1.50।") == "মূল্য এক বাংলাদেশী টাকা পঞ্চাশ পয়সা"
    assert TextNormalizerFactory.create("ben")("মূল্য ৳1.50।") == (
        "মূল্য এক বাংলাদেশী টাকা পঞ্চাশ পয়সা"
    )
