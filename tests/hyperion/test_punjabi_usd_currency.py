"""Tests for explicitly identified U.S. dollar amounts in Punjabi."""

from hyperion.text_norm.punjabi_number_normalizer import (
    PunjabiDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.punjabi_text_normalizer import PunjabiTextNormalizer
from hyperion.text_norm.text_normalizer_factory import TextNormalizerFactory


def test_punjabi_gurmukhi_expands_explicit_usd_amounts() -> None:
    """Render USD codes as Punjabi Gurmukhi currency phrases."""
    normalize = PunjabiDigitsToWordsNumberNormalizer()
    examples = {
        "USD 1": "ਇੱਕ ਯੂ.ਐਸ. ਡਾਲਰ",
        "US$ 1.25": "ਇੱਕ ਯੂ.ਐਸ. ਡਾਲਰ ਪੱਚੀ ਸੈਂਟ",
        "1.01 USD": "ਇੱਕ ਯੂ.ਐਸ. ਡਾਲਰ ਇੱਕ ਸੈਂਟ",
        "−USD 0.05": "ਮਾਈਨਸ ਸਿਫਰ ਯੂ.ਐਸ. ਡਾਲਰ ਪੰਜ ਸੈਂਟ",
        "USD 1,234.56": "ਹਜ਼ਾਰ ਦੋ ਸੌ ਚੌਂਤੀ ਯੂ.ਐਸ. ਡਾਲਰ ਛਪੰਜਾ ਸੈਂਟ",
        "NZD 1.25": "ਇੱਕ ਨਿਊਜ਼ੀਲੈਂਡ ਡਾਲਰ ਪੱਚੀ ਸੈਂਟ",
        "NZ$ 2.01": "ਦੋ ਨਿਊਜ਼ੀਲੈਂਡ ਡਾਲਰ ਇੱਕ ਸੈਂਟ",
        "GBP 1.01": "ਇੱਕ ਬ੍ਰਿਟਿਸ਼ ਪੌਂਡ ਇੱਕ ਪੈਨੀ",
        "2.50 GBP": "ਦੋ ਬ੍ਰਿਟਿਸ਼ ਪੌਂਡ ਪੰਜਾਹ ਪੈਸੇ",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    uk_locale = PunjabiDigitsToWordsNumberNormalizer(dialect="pa-GB")
    assert uk_locale("£ 1.01") == "ਇੱਕ ਬ੍ਰਿਟਿਸ਼ ਪੌਂਡ ਇੱਕ ਪੈਨੀ"


def test_punjabi_usd_preserves_ambiguous_and_unsupported_amounts() -> None:
    """Keep ambiguous symbols and unsupported amount syntax unchanged."""
    normalize = PunjabiDigitsToWordsNumberNormalizer()
    for source in (
        "$1.50",
        "£1.50",
        "USD 01.50",
        "USD 1.005",
        "USD 1,23.50",
        "GBP 1.005",
        "NZD 1.005",
    ):
        assert normalize(source) == source
    assert PunjabiTextNormalizer()("£1.50") == "£1.50"

    # No validated Shahmukhi U.S. dollar name was found.
    shahmukhi = PunjabiDigitsToWordsNumberNormalizer(script="shahmukhi")
    assert shahmukhi("USD 1.25") == "USD 1.25"
    assert shahmukhi("NZD 1.25") == "NZD 1.25"
    shahmukhi_text = PunjabiTextNormalizer(script="shahmukhi")
    assert shahmukhi_text("USD 1.25") == "usd 1.25"


def test_punjabi_text_normalizer_expands_explicit_usd() -> None:
    """Verify USD conversion survives Punjabi text cleanup."""
    normalize = PunjabiTextNormalizer()
    assert normalize("USD 1.25") == "ਇੱਕ ਯੂ ਐਸ ਡਾਲਰ ਪੱਚੀ ਸੈਂਟ"

    uk_normalize = PunjabiTextNormalizer(dialect="pa-GB")
    assert uk_normalize("£1.25") == "ਇੱਕ ਬ੍ਰਿਟਿਸ਼ ਪੌਂਡ ਪੱਚੀ ਪੈਸੇ"

    factory_normalize = TextNormalizerFactory.create("pan", dialect="pa-GB")
    assert factory_normalize("£1.25") == "ਇੱਕ ਬ੍ਰਿਟਿਸ਼ ਪੌਂਡ ਪੱਚੀ ਪੈਸੇ"
