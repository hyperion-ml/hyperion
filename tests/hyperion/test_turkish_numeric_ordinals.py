"""Turkish numeric ordinal suffixes follow TDK spelling conventions."""

from hyperion.text_norm.turkish_number_normalizer import (
    TurkishDigitsToWordsNumberNormalizer,
)


def test_tdk_apostrophe_suffix_ordinals_are_spoken_as_turkish_ordinals() -> None:
    normalize = TurkishDigitsToWordsNumberNormalizer()

    assert normalize("2’nci 8’inci 1'inci 3'üncü 4'üncü") == (
        "ikinci sekizinci birinci üçüncü dördüncü"
    )
    assert normalize("12'nci 21'inci 100'üncü 1000'inci") == (
        "on ikinci yirmi birinci yüzüncü bininci"
    )


def test_invalid_or_ambiguous_turkish_ordinal_forms_are_preserved() -> None:
    normalize = TurkishDigitsToWordsNumberNormalizer()

    assert normalize("02'nci 2'inci 8'ıncı 1.000 1,5") == (
        "02'nci 2'inci 8'ıncı 1.000 bir virgül beş"
    )
