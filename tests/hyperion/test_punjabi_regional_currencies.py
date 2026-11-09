"""Punjabi currency output backed by regional locale data."""

from hyperion.text_norm.punjabi_number_normalizer import (
    PunjabiDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.punjabi_text_normalizer import PunjabiTextNormalizer


def test_punjabi_expands_explicit_canadian_and_australian_dollars() -> None:
    normalize = PunjabiDigitsToWordsNumberNormalizer()
    examples = {
        "CAD 1.25": "ਇੱਕ ਕੇਨੇਡਿਆਈ ਡਾਲਰ ਪੱਚੀ ਸੈਂਟ",
        "CA$ 1.25": "ਇੱਕ ਕੇਨੇਡਿਆਈ ਡਾਲਰ ਪੱਚੀ ਸੈਂਟ",
        "A$2.50": "ਦੋ ਆਸਟ੍ਰੇਲੀਆਈ ਡਾਲਰ ਪੰਜਾਹ ਸੈਂਟ",
        "−AUD 0.01": "ਮਾਈਨਸ ਸਿਫਰ ਆਸਟ੍ਰੇਲੀਆਈ ਡਾਲਰ ਇੱਕ ਸੈਂਟ",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected
        assert PunjabiTextNormalizer()(source) == expected


def test_punjabi_preserves_ambiguous_or_unsupported_dollar_forms() -> None:
    normalize = PunjabiDigitsToWordsNumberNormalizer()
    for source in ("$1.50", "CAD 1.005", "AUD 1.005", "A$ 1.005", "CA$ 01.50"):
        assert normalize(source) == source

    # No validated Shahmukhi currency-name forms were found for CAD/AUD.
    shahmukhi = PunjabiDigitsToWordsNumberNormalizer(script="shahmukhi")
    assert shahmukhi("CAD 1.25") == "CAD 1.25"
