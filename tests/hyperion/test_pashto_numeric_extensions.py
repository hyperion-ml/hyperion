"""Regression coverage for sourced Pashto numeric-expression conventions."""

from hyperion.text_norm.pashto_number_normalizer import (
    PashtoDigitsToWordsNumberNormalizer,
)


def test_pashto_cldr_decimal_and_group_separators():
    normalize = PashtoDigitsToWordsNumberNormalizer()

    # CLDR Pashto uses U+066C for grouping and U+066B for the decimal mark.
    assert normalize("۱۲۳٬۴۵۶٫۷") == (
        "یو لک در ویشت زره څلور سوه شپږ پنځوس عشاریه اووه"
    )
    assert normalize("AFN ۱٬۲۳۴٫۵۰") == ("یو زر دوه سوه څلور دیرش افغانۍ او پنځوس پوله")
    assert normalize("−۱٬۲۳۴٫۰۵٪") == (
        "منفي یو زر دوه سوه څلور دیرش عشاریه صفر پنځه سلنه"
    )

    from hyperion.text_norm.pashto_text_normalizer import PashtoTextNormalizer

    normalize_text = PashtoTextNormalizer()
    assert normalize_text("شمېره: ۱۲۳٬۴۵۶٫۷") == (
        "شمېره یو لک در ویشت زره څلور سوه شپږ پنځوس عشاریه اووه"
    )
    assert normalize_text("۱٬۲۳") == "۱٬۲۳"


def test_pashto_sourced_percent_and_scientific_reading_conventions():
    normalize = PashtoDigitsToWordsNumberNormalizer()

    # Taand gives written-out percentage forms, including ``پنځوس سلنه``.
    assert normalize("50%") == "پنځوس سلنه"
    assert normalize("1% 2٪ 3％") == "يو سلنه دوه سلنه درې سلنه"

    # The exponent wording is a deterministic readout composed from the
    # Pashto mathematics terms documented in the Grade 7 science text.
    assert normalize("1×10^3") == "يو ضرب د لس په طاقت درې"
    assert normalize("−2×10^+4") == "منفي دوه ضرب د لس په طاقت مثبت څلور"


def test_pashto_preserves_malformed_and_non_decimal_numeric_expressions():
    normalize = PashtoDigitsToWordsNumberNormalizer()

    for text in (
        "۱٬۲۳",
        "۱٬۲۳۴٬۵۶",
        "۰۱٬۲۳۴",
        "AFN ۱٬۲۳٫۵۰",
        "۲۰۲۴-۱۰-۲۲",
        "۱۲:۳۰",
        "۱/۲",
        "1e3%",
        "1e3.4",
    ):
        assert normalize(text) == text
