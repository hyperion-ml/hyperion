"""Coverage for explicit Bhutanese ngultrum amounts in Nepali."""

from hyperion.text_norm.nepali_number_normalizer import (
    NepaliDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.nepali_text_normalizer import NepaliTextNormalizer


def test_nepali_explicit_btn_whole_amounts_use_cldr_name() -> None:
    """Expand BTN whole amounts while retaining the identified currency."""
    normalize = NepaliDigitsToWordsNumberNormalizer()
    examples = {
        "BTN 0": "शून्य भुटानी एन्‌गुल्ट्रुम",
        "BTN 1": "एक भुटानी एन्‌गुल्ट्रुम",
        "2 BTN": "दुई भुटानी एन्‌गुल्ट्रुम",
        "+BTN 1": "धनात्मक एक भुटानी एन्‌गुल्ट्रुम",
        "BTN 2,500": "दुई हजार पाँच सय भुटानी एन्‌गुल्ट्रुम",
        "−BTN 2,500": "ऋणात्मक दुई हजार पाँच सय भुटानी एन्‌गुल्ट्रुम",
        "BTN १,०००": "एक हजार भुटानी एन्‌गुल्ट्रुम",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected


def test_nepali_btn_text_normalizer_preserves_unsupported_amounts() -> None:
    """Keep uncertain BTN subunits and malformed values intact."""
    normalize = NepaliTextNormalizer()
    assert normalize("भुटानी रकम BTN 2,500।") == (
        "भुटानी रकम दुई हजार पाँच सय भुटानी एन्‌गुल्ट्रुम"
    )
    assert normalize("मूल्य +BTN 1।") == ("मूल्य धनात्मक एक भुटानी एन्‌गुल्ट्रुम")
    for source in (
        "BTN 1.50",
        "BTN 1,00",
        "BTN 01",
        "BTN 10000000000000",
    ):
        assert normalize(source) == source.lower()
