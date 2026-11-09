"""Regression tests for sourced Luxembourgish euro number forms."""

from hyperion.text_norm.luxembourgish_number_normalizer import (
    LuxembourgishDigitsToWordsNumberNormalizer,
)


def test_luxembourgish_euro_amounts_follow_speak_lu_example() -> None:
    normalize = LuxembourgishDigitsToWordsNumberNormalizer()
    assert normalize("1.250,50 €") == "dausendzweehonnertfofzeg Euro fofzeg"
    assert normalize("EUR 1.250,50") == "dausendzweehonnertfofzeg Euro fofzeg"
    assert normalize("1.250 €") == "dausendzweehonnertfofzeg Euro"


def test_luxembourgish_euro_amounts_preserve_unsupported_forms() -> None:
    normalize = LuxembourgishDigitsToWordsNumberNormalizer()
    assert normalize("1.250,500 €") == "1.250,500 €"
    assert normalize("1,5 €") == "1,5 €"
    assert normalize("+1.250,50 €") == "plus dausendzweehonnertfofzeg Euro fofzeg"
    assert normalize("2024-10-22") == "2024-10-22"


def test_luxembourgish_scaled_euro_amounts_use_sourced_million_forms() -> None:
    normalize = LuxembourgishDigitsToWordsNumberNormalizer()

    assert normalize("1 Millioun Euro") == "eng millioun Euro"
    assert normalize("1,5 Milliounen Euro") == ("eent komma fënnef milliounen Euro")
    assert normalize("2 Milliounen EUR") == "zwou milliounen Euro"
    assert normalize("40 Milliounen Euro") == "véierzeg milliounen Euro"
    assert normalize("−40 Milliounen €") == "minus véierzeg milliounen Euro"
    assert normalize("999 Milliounen Euro") == "nénghonnertnéngannonzeg milliounen Euro"


def test_luxembourgish_scaled_euro_amounts_support_billion_forms() -> None:
    normalize = LuxembourgishDigitsToWordsNumberNormalizer()

    assert normalize("1 Milliard Euro") == "eng milliard Euro"
    assert normalize("2 Milliarden EUR") == "zwou Milliarden Euro"
    assert normalize("3 Milliarden Euro") == "dräi Milliarden Euro"
    assert normalize("−2 Milliarden €") == "minus zwou Milliarden Euro"
    assert normalize("999 Milliarden Euro") == (
        "nénghonnertnéngannonzeg Milliarden Euro"
    )


def test_luxembourgish_scaled_euro_amounts_support_sourced_decimals() -> None:
    """Read decimal coefficients from Luxembourg's official budget speech.

    The 2022 budget speech uses ``2,6 Milliarden Euro``, ``1,175 Milliarden
    Euro``, ``+1,2 Milliarden Euro``, and ``-2,3 Milliarden Euro``.
    """
    normalize = LuxembourgishDigitsToWordsNumberNormalizer()

    assert normalize("2,6 Milliarden Euro") == ("zwee komma sechs milliarden Euro")
    assert normalize("1,175 Milliarden Euro") == (
        "eent komma eent siwen fënnef milliarden Euro"
    )
    assert normalize("+1,2 Milliarden Euro") == "plus eent komma zwee milliarden Euro"
    assert normalize("-2,3 Milliarden Euro") == (
        "minus zwee komma dräi milliarden Euro"
    )
    assert normalize("1,2 Milliounen EUR") == "eent komma zwee milliounen Euro"

    for source in (
        "1,2 Milliard Euro",
        "2,3 Millioun Euro",
        "1,2345 Milliarden Euro",
        "1.175 Milliarden Euro",
    ):
        assert normalize(source) == source


def test_luxembourgish_scaled_euro_amounts_preserve_invalid_scale_forms() -> None:
    normalize = LuxembourgishDigitsToWordsNumberNormalizer()

    assert normalize("1 Milliounen Euro") == "1 Milliounen Euro"
    assert normalize("2 Millioun Euro") == "2 Millioun Euro"
    assert normalize("1000 Milliounen Euro") == "1000 Milliounen Euro"
    assert normalize("1 Milliarden Euro") == "1 Milliarden Euro"
    assert normalize("2 Milliard Euro") == "2 Milliard Euro"
    assert normalize("1000 Milliarden Euro") == "1000 Milliarden Euro"


def test_luxembourgish_text_pipeline_preserves_and_expands_euro_amounts() -> None:
    from hyperion.text_norm.luxembourgish_text_normalizer import (
        LuxembourgishTextNormalizer,
    )

    assert LuxembourgishTextNormalizer()("Dat kascht 1.250,50 €.") == (
        "dat kascht dausendzweehonnertfofzeg Euro fofzeg"
    )
    assert LuxembourgishTextNormalizer()("De Montant ass 40 Milliounen Euro.") == (
        "de montant ass véierzeg milliounen Euro"
    )
    assert LuxembourgishTextNormalizer()("De Budget läit bei 2,6 Milliarden Euro.") == (
        "de budget läit bei zwee komma sechs milliarden Euro"
    )
    assert LuxembourgishTextNormalizer()("Budget 1,5 Milliounen Euro.") == (
        "budget eent komma fënnef milliounen Euro"
    )
    assert LuxembourgishTextNormalizer()("Dat kascht 1.250,500 €.") == (
        "dat kascht 1.250,500 €"
    )
