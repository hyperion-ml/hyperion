"""Scaled Khmer USD/KHR amount normalization."""

from hyperion.text_norm.khmer_number_normalizer import (
    KhmerDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.khmer_text_normalizer import KhmerTextNormalizer


def test_khmer_scaled_usd_and_khr_amounts():
    normalize = KhmerDigitsToWordsNumberNormalizer()
    examples = {
        "USD 3 million": "បីលាន ដុល្លារ",
        "US$ 3 លាន": "បីលាន ដុល្លារ",
        "3 លាន USD": "បីលាន ដុល្លារ",
        "USD 1.5 million": "មួយលានប្រាំសែន ដុល្លារ",
        "USD 1.0000001 million": "មួយលាន ដុល្លារ ដប់ សេន",
        "KHR 3 million": "បីលាន រៀល",
        "KHR 1.5 million": "មួយលានប្រាំសែន រៀល",
        "−USD 3 billion": "ដក បីប៊ីលាន ដុល្លារ",
    }
    for expression, expected in examples.items():
        assert normalize(expression) == expected, expression


def test_khmer_scaled_currency_preserves_unsupported_amounts_and_text_pipeline():
    normalize = KhmerDigitsToWordsNumberNormalizer()
    for expression in (
        "USD 1.5 trillion",
        "USD 01 million",
        "USD 1.0000000001 million",
        "KHR 1.0000001 million",
        "USD 1.5 million 2",
    ):
        assert normalize(expression) == expression

    assert KhmerTextNormalizer()("USD 3 លាន") == "បីលាន ដុល្លារ"
