"""Tests for source-backed Khmer numeric-expression normalization."""

from hyperion.text_norm.khmer_number_normalizer import (
    KhmerDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.khmer_text_normalizer import KhmerTextNormalizer


def test_khmer_decimal_sign_and_percent_examples() -> None:
    normalize = KhmerDigitsToWordsNumberNormalizer()

    # Code-C's Khmer TTS paper, pp. 14–15, gives decimal and negative forms.
    assert normalize("123.001") == "មួយរយម្ភៃបី ចុច សូន្យ សូន្យ មួយ"
    assert normalize("-123.0012") == ("ដក មួយរយម្ភៃបី ចុច សូន្យ សូន្យ មួយ ពីរ")
    assert normalize("−2.5") == "ដក ពីរ ចុច ប្រាំ"
    assert normalize("១២៣.០០១") == "មួយរយម្ភៃបី ចុច សូន្យ សូន្យ មួយ"
    assert normalize("1,234.5") == "មួយពាន់ពីររយសាមសិបបួន ចុច ប្រាំ"

    # KhmerMath's grade 9 lesson establishes percentage terminology and use.
    assert normalize("50%") == "ហាសិប ភាគរយ"
    assert normalize("-50%") == "ដក ហាសិប ភាគរយ"


def test_khmer_explicit_riel_and_usd_amounts() -> None:
    normalize = KhmerDigitsToWordsNumberNormalizer()

    # The National Bank identifies KHR as Cambodia's currency; Code-C's
    # toolkit documents both USD and KHR forms and gives a $100.25 example.
    assert normalize("KHR 100") == "មួយរយ រៀល"
    assert normalize("100៛") == "មួយរយ រៀល"
    assert normalize("100 រៀល") == "មួយរយ រៀល"
    assert normalize("USD 100.25") == "មួយរយ ដុល្លារ ម្ភៃប្រាំ សេន"
    assert normalize("US$0.50") == "សូន្យ ដុល្លារ ហាសិប សេន"
    assert normalize("-USD 1.05") == "ដក មួយ ដុល្លារ ប្រាំ សេន"


def test_khmer_preserves_ambiguous_or_unsupported_numeric_forms() -> None:
    normalize = KhmerDigitsToWordsNumberNormalizer()

    assert normalize("$12") == "$12"
    assert normalize("KHR 100.50") == "KHR 100.50"
    assert normalize("USD 1.234") == "USD 1.234"
    assert normalize("1e3") == "មួយ គុណ ដប់ ស្វ័យគុណ បី"
    assert normalize("2024-01-02") == "2024-01-02"
    assert normalize("10:30") == "10:30"
    assert normalize("10000001") == "ដប់លានមួយ"


def test_khmer_text_normalizer_allows_supported_expressions_through_pipeline() -> None:
    normalize = KhmerTextNormalizer()

    assert normalize("USD 100.25 and KHR 100") == (
        "មួយរយ ដុល្លារ ម្ភៃប្រាំ សេន and មួយរយ រៀល"
    )
