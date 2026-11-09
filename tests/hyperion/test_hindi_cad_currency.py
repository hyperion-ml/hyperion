"""Hindi rendering of explicitly identified Canadian dollar amounts.

Statistics Canada and the Australian Bureau of Statistics report Hindi
speakers in Canada and Australia. Hindi CLDR 49 supplies the CAD/AUD dollar
names and ``सेंट``; the Canadian and Australian Currency Acts define one cent
as one hundredth of a dollar.
"""

from hyperion.text_norm.hindi_number_normalizer import (
    HindiDigitsToWordsNumberNormalizer,
)


def test_hindi_spells_explicit_cad_amounts_and_scientific_values() -> None:
    normalize = HindiDigitsToWordsNumberNormalizer()
    examples = {
        "CAD 0": "शून्य कनाडाई डॉलर",
        "CAD 1": "एक कनाडाई डॉलर",
        "CA$ 5": "पाँच कनाडाई डॉलर",
        "1.50 CAD": "एक कनाडाई डॉलर पचास सेंट",
        "−CAD 0.01": "माइनस शून्य कनाडाई डॉलर एक सेंट",
        "CAD 1,23,456.05": ("एक लाख तेईस हज़ार चार सौ छप्पन कनाडाई डॉलर पाँच सेंट"),
        "CAD 1e3": "एक गुणा दस की घात तीन कनाडाई डॉलर",
        "AUD 1.05": "एक ऑस्ट्रेलियाई डॉलर पाँच सेंट",
        "A$ 0.50": "शून्य ऑस्ट्रेलियाई डॉलर पचास सेंट",
        "AUD 1e3": "एक गुणा दस की घात तीन ऑस्ट्रेलियाई डॉलर",
    }

    for source, expected in examples.items():
        assert normalize(source) == expected


def test_hindi_preserves_ambiguous_or_unsupported_cad_amounts() -> None:
    normalize = HindiDigitsToWordsNumberNormalizer()
    for source in (
        "$ 1.50",
        "CAD 1.005",
        "CAD 01.50",
        "CAD 1,23.50",
        "AUD 1.005",
        "AUD 01.50",
    ):
        assert normalize(source) == source
