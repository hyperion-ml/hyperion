"""Tamil rendering of explicitly identified Canadian dollar amounts.

Statistics Canada reports Tamil as a mother tongue in the 2021 Census.
CLDR 49 supplies Tamil CAD singular/plural names and the Tamil rendering of
``cent``. Canada's Currency Act defines a cent as one hundredth of a dollar.
"""

from hyperion.text_norm.tamil_number_normalizer import (
    TamilDigitsToWordsNumberNormalizer,
)


def test_tamil_spells_explicit_canadian_dollar_amounts() -> None:
    normalize = TamilDigitsToWordsNumberNormalizer()
    examples = {
        "CAD 0": "பூஜ்ஜியம் கனடியன் டாலர்கள்",
        "CAD 1": "ஒன்று கனடியன் டாலர்",
        "2 CAD": "இரண்டு கனடியன் டாலர்கள்",
        "CA$ 1.25": "ஒன்று கனடியன் டாலர் மற்றும் இருபத்து ஐந்து சென்ட்",
        "CAD 0.05": "பூஜ்ஜியம் கனடியன் டாலர்கள் மற்றும் ஐந்து சென்ட்",
        "−CAD 1.01": "எதிர்ம ஒன்று கனடியன் டாலர் மற்றும் ஒன்று சென்ட்",
        "CAD 1,23,456.50": (
            "ஒரு லட்சத்து இருபத்து மூன்று ஆயிரத்து நானூற்று ஐம்பத்து ஆறு "
            "கனடியன் டாலர்கள் மற்றும் ஐம்பது சென்ட்"
        ),
    }

    for source, expected in examples.items():
        assert normalize(source) == expected


def test_tamil_preserves_ambiguous_or_unsupported_dollar_amounts() -> None:
    normalize = TamilDigitsToWordsNumberNormalizer()
    for source in ("$ 1.25", "CAD 1.005", "CAD 01.25", "CAD 1,23.45"):
        assert normalize(source) == source
