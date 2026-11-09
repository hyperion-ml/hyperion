"""Tamil rendering for explicitly coded Gulf currency amounts."""

from hyperion.text_norm.tamil_number_normalizer import (
    TamilDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.tamil_text_normalizer import TamilTextNormalizer


def test_tamil_renders_gulf_currencies_with_their_minor_unit_scales():
    normalize = TamilDigitsToWordsNumberNormalizer()
    examples = {
        "AED 1.50": ("ஒன்று ஐக்கிய அரபு எமிரேட்ஸ் திர்ஹாம் மற்றும் ஐம்பது ஃபில்ஸ்"),
        "−SAR 0.01": "எதிர்ம பூஜ்ஜியம் சவுதி ரியால்கள் மற்றும் ஒன்று ஹலாலா",
        "QAR 2.05": "இரண்டு கத்தாரி ரியால்கள் மற்றும் ஐந்து திர்ஹம்",
        "OMR 1.005": "ஒன்று ஓமானி ரியால் மற்றும் ஐந்து பைசா",
        "KWD 0.001": "பூஜ்ஜியம் குவைத்தி தினார்கள் மற்றும் ஒன்று ஃபில்ஸ்",
        "1.025 BHD": "ஒன்று பஹ்ரைனி தினார் மற்றும் இருபத்து ஐந்து ஃபில்ஸ்",
        "+BHD 2": "நேர்ம இரண்டு பஹ்ரைனி தினார்கள்",
        "AED ௧.௫௦": ("ஒன்று ஐக்கிய அரபு எமிரேட்ஸ் திர்ஹாம் மற்றும் ஐம்பது ஃபில்ஸ்"),
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    assert TamilTextNormalizer()("கட்டணம் KWD 0.001") == (
        "கட்டணம் பூஜ்ஜியம் குவைத்தி தினார்கள் மற்றும் ஒன்று ஃபில்ஸ்"
    )


def test_tamil_preserves_unsupported_gulf_currency_amounts_atomically():
    normalize = TamilDigitsToWordsNumberNormalizer()
    for source in (
        "OMR 1.0001",
        "SAR 1.001",
        "KWD 1.0000",
        "BHD 01.500",
        "QAR 1,23.50",
        "AED 1.500",
        "SAR 1.50%",
        "+OMR 1.500%",
    ):
        assert normalize(source) == source
