"""Tests for scaled Hausa naira amounts."""

from hyperion.text_norm.hausa_number_normalizer import (
    HausaDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.hausa_text_normalizer import HausaTextNormalizer


def test_hausa_scaled_ngn_amounts_use_exact_scale_arithmetic():
    normalize = HausaDigitsToWordsNumberNormalizer()
    examples = {
        "NGN 10 miliyan": "naira miliyan goma",
        "₦1.5 miliyan": "naira miliyan ɗaya da dubu ɗari biyar",
        "-NGN 1.5 biliyan": "korau naira biliyan ɗaya da miliyan ɗari biyar",
        "2 miliyan NGN": "naira miliyan biyu",
        "0.5 dubu NGN": "naira ɗari biyar",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    assert HausaTextNormalizer()("NGN 10 miliyan") == "naira miliyan goma"


def test_hausa_scaled_ngn_preserves_invalid_or_unsupported_forms():
    normalize = HausaDigitsToWordsNumberNormalizer()
    for source in (
        "+NGN 1.5 miliyan",
        "NGN 01 miliyan",
        "NGN 1.0000001 dubu",
        "NGN 1000 biliyan",
        "NGN 1,5 miliyan",
        "NGN 1.5 triliyan",
    ):
        assert normalize(source) == source, source
