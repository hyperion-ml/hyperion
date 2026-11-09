"""Hindi rendering of explicitly identified Mauritian rupee amounts.

The 2022 Mauritius census reports Hindi among resident languages, the Bank of
Mauritius Act establishes 100 cents per rupee, and Unicode CLDR provides the
Hindi major-unit name. Scaled amounts reuse the independently documented Hindi
lakh/crore composition and are rendered only when conversion is exact.
"""

from hyperion.text_norm.hindi_number_normalizer import (
    HindiDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.hindi_text_normalizer import HindiTextNormalizer


def test_hindi_spells_explicit_mur_amounts() -> None:
    examples = {
        "MUR 0": "शून्य मॉरिशियन रुपये",
        "MUR 1": "एक मॉरिशियन रुपया",
        "MUR 5": "पाँच मॉरिशियन रुपये",
        "1.50 MUR": "एक मॉरिशियन रुपया पचास सेंट",
        "−MUR 0.01": "माइनस शून्य मॉरिशियन रुपये एक सेंट",
        "MUR 1,23,456.05": ("एक लाख तेईस हज़ार चार सौ छप्पन मॉरिशियन रुपये पाँच सेंट"),
        "MUR 2 लाख": "दो लाख मॉरिशियन रुपये",
        "MUR 1.5 लाख": "एक लाख पचास हज़ार मॉरिशियन रुपये",
        "MUR 1e3": "एक गुणा दस की घात तीन मॉरिशियन रुपये",
        "MUR 1.01e3": ("एक दशमलव शून्य एक गुणा दस की घात तीन मॉरिशियन रुपये"),
        "+MUR 1": "धनात्मक एक मॉरिशियन रुपया",
    }
    normalize = HindiDigitsToWordsNumberNormalizer()
    for source, expected in examples.items():
        assert normalize(source) == expected
        assert HindiTextNormalizer()(source) == expected


def test_hindi_preserves_ambiguous_or_unsupported_mur_amounts() -> None:
    normalize = HindiDigitsToWordsNumberNormalizer()
    for source in (
        "MUR 1.005",
        "MUR 01.50",
        "MUR 1,23.50",
        "MUR 1e",
        "MUR 1e10000000000000",
    ):
        assert normalize(source) == source
