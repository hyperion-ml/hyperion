"""Luxembourgish mixed million and billion cardinal composition."""

from hyperion.text_norm.luxembourgish_number_normalizer import (
    LuxembourgishDigitsToWordsNumberNormalizer,
)


def test_luxembourgish_composes_mixed_billion_million_and_thousand_groups() -> None:
    normalize = LuxembourgishDigitsToWordsNumberNormalizer()

    # Numbertext.org independently provides this Luxembourgish rendering for
    # 1,792,890,524; its output confirms the mixed-scale word order.
    assert normalize("1792890524") == (
        "eng milliard siwenhonnertzweeannonzeg milliounen "
        "aachthonnertnonzegdausendfënnefhonnertvéieranzwanzeg"
    )


def test_luxembourgish_mixed_billion_cardinals_support_signs_and_boundaries() -> None:
    normalize = LuxembourgishDigitsToWordsNumberNormalizer()

    assert normalize("−1234567890") == (
        "minus eng milliard zweehonnertvéierandrësseg milliounen "
        "fënnefhonnertsiwenansechzegdausendaachthonnertnonzeg"
    )
    assert normalize("999999999999") == (
        "nénghonnertnéngannonzeg Milliarden "
        "nénghonnertnéngannonzeg milliounen "
        "nénghonnertnéngannonzegdausendnénghonnertnéngannonzeg"
    )
    assert normalize("1000000000000") == "1000000000000"


def test_luxembourgish_whole_euro_amounts_use_billion_cardinal_range() -> None:
    normalize = LuxembourgishDigitsToWordsNumberNormalizer()

    assert normalize("EUR 1000000000") == "eng milliard Euro"
    assert normalize("EUR 999999999999") == (
        "nénghonnertnéngannonzeg Milliarden "
        "nénghonnertnéngannonzeg milliounen "
        "nénghonnertnéngannonzegdausendnénghonnertnéngannonzeg Euro"
    )
    assert normalize("EUR 1000000000000") == "EUR 1000000000000"

    # Decimal EUR amounts retain the separately validated one-million limit.
    assert normalize("EUR 1000001,50") == "EUR 1000001,50"
    assert normalize("1000000000,5") == "eng milliard komma fënnef"


def test_luxembourgish_decimal_and_percentage_components_use_plain_cardinal_range():
    normalize = LuxembourgishDigitsToWordsNumberNormalizer()
    # Numbertext.org independently attests the whole-number composition; the
    # decimal comma and percent word follow the cited Luxembourgish examples.
    whole = (
        "eng milliard siwenhonnertzweeannonzeg milliounen "
        "aachthonnertnonzegdausendfënnefhonnertvéieranzwanzeg"
    )
    assert normalize("1792890524,5") == f"{whole} komma fënnef"
    assert normalize("1792890524,5 Prozent") == f"{whole} komma fënnef prozent"
    assert normalize("1792890524%") == f"{whole} prozent"
    assert normalize("999999999999,5") == (
        "nénghonnertnéngannonzeg Milliarden "
        "nénghonnertnéngannonzeg milliounen "
        "nénghonnertnéngannonzegdausendnénghonnertnéngannonzeg komma fënnef"
    )
    assert normalize("1000000000000,5") == "1000000000000,5"
    assert normalize("1000000000000 Prozent") == "1000000000000 Prozent"

    from hyperion.text_norm.luxembourgish_text_normalizer import (
        LuxembourgishTextNormalizer,
    )

    assert LuxembourgishTextNormalizer()("1792890524,5 Prozent") == (
        f"{whole} komma fënnef prozent"
    )
