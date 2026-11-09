"""Gujarati normalization of explicitly identified U.S. dollar amounts."""

from hyperion.text_norm.gujarati_number_normalizer import (
    GujaratiDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.gujarati_text_normalizer import GujaratiTextNormalizer


def test_gujarati_expands_explicit_usd_amounts() -> None:
    """Render USD codes with Gujarati dollar and cent terminology."""
    normalize = GujaratiDigitsToWordsNumberNormalizer()
    examples = {
        "USD 0": "શૂન્ય અમેરિકી ડોલર",
        "USD 1": "એક અમેરિકી ડોલર",
        "USD 2.05": "બે અમેરિકી ડોલર પાંચ સેન્ટ",
        "−USD 1.50": "ઋણ એક અમેરિકી ડોલર પચાસ સેન્ટ",
        "+USD 1.01": "ધન એક અમેરિકી ડોલર એક સેન્ટ",
        "US$ 1,234.56": "હજાર બસો ચોત્રીસ અમેરિકી ડોલર છપ્પન સેન્ટ",
        "USD 1,23,456.78": (
            "લાખ તેવીસ હજાર ચારસો છપ્પન અમેરિકી ડોલર " "ઇઠ્યોતેર સેન્ટ"
        ),
        "USD ૧.૦૫": "એક અમેરિકી ડોલર પાંચ સેન્ટ",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source


def test_gujarati_preserves_ambiguous_or_unsupported_usd_forms() -> None:
    """Keep bare dollar signs, malformed amounts, and excessive precision."""
    normalize = GujaratiDigitsToWordsNumberNormalizer()
    for source in (
        "$1.50",
        "USD 01.50",
        "USD 1.005",
        "USD 1,23.50",
        "USD 1e3",
        "USD 1+2",
    ):
        assert normalize(source) == source, source


def test_gujarati_text_normalizer_expands_explicit_usd() -> None:
    """Verify USD amounts survive forward parsing and text cleanup."""
    normalize = GujaratiTextNormalizer()
    assert normalize("ચુકવણી: USD 2.05.") == "ચુકવણી બે અમેરિકી ડોલર પાંચ સેન્ટ"
