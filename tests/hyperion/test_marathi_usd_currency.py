"""Marathi rendering of explicitly identified US dollar amounts."""

from hyperion.text_norm.marathi_number_normalizer import (
    MarathiDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.marathi_text_normalizer import MarathiTextNormalizer


def test_marathi_usd_major_and_minor_units():
    normalize = MarathiDigitsToWordsNumberNormalizer()
    assert normalize("USD 0") == "शून्य यूएस डॉलर्स"
    assert normalize("USD 1") == "एक यूएस डॉलर"
    assert normalize("US$ 2.05") == "दोन यूएस डॉलर्स पाच सेंट्स"
    assert normalize("USD 1.01") == "एक यूएस डॉलर एक सेंट"
    assert normalize("USD 0.01") == "शून्य यूएस डॉलर्स एक सेंट"
    assert normalize("USD १.०१") == "एक यूएस डॉलर एक सेंट"
    assert normalize("1 USD") == "एक यूएस डॉलर"


def test_marathi_usd_supports_signs_and_grouping():
    normalize = MarathiDigitsToWordsNumberNormalizer()
    assert normalize("−USD 1.50") == "ऋण एक यूएस डॉलर पन्नास सेंट्स"
    assert normalize("+US$ 1,234.56") == (
        "धन एक हजार दोनशे चौतीस यूएस डॉलर्स छप्पन्न सेंट्स"
    )
    assert normalize("USD 1,23,456.78") == (
        "एक लाख तेवीस हजार चारशे छप्पन्न यूएस डॉलर्स अठ्ठ्याहत्तर सेंट्स"
    )


def test_marathi_usd_preserves_ambiguous_or_unsupported_amounts():
    normalize = MarathiDigitsToWordsNumberNormalizer()
    for value in ("$1.50", "USD 01.50", "USD 1.234", "USD 1,23.45"):
        assert normalize(value) == value


def test_marathi_text_pipeline_normalizes_explicit_usd_amounts():
    normalize = MarathiTextNormalizer()
    canonical = "एक यूएस डॉलर एक सेंट आणि दोन यूएस डॉलर्स पाच सेंट्स"
    assert normalize("USD 1.01 आणि US$ 2.05") == canonical
    assert normalize(canonical) == canonical
    assert normalize("एक यूएस डॉलर एक सेंट") == normalize("USD 1.01")
    assert normalize("दोन यूएस डॉलर्स पाच सेंट्स") == normalize("US$ 2.05")
    assert normalize("USD 1.234") == "usd 1.234"
