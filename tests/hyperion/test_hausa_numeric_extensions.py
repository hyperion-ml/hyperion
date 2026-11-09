"""Regression tests for Hausa decimal and percentage normalization."""

from hyperion.text_norm.hausa_number_normalizer import (
    HausaDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.hausa_text_normalizer import HausaTextNormalizer
from hyperion.text_norm.multilingual_text_normalizer import MultilingualTextNormalizer


def test_hausa_digits_to_words_supports_point_decimals_and_percentages() -> None:
    """Use the sourced Hausa decimal marker and percentage construction."""
    normalize = HausaDigitsToWordsNumberNormalizer()
    cases = {
        "129.4": "ɗari da ashirin da tara da digo huɗu",
        "1.05": "ɗaya da digo sifiri biyar",
        "0.0": "sifiri da digo sifiri",
        "50%": "kashi hamsin cikin ɗari",
        "97.5%": "kashi casa’in da bakwai da digo biyar cikin ɗari",
        "0%": "kashi sifiri cikin ɗari",
        "-5": "korau biyar",
        "−1.5": "korau ɗaya da digo biyar",
        "-97.5%": "korau kashi casa’in da bakwai da digo biyar cikin ɗari",
        "-NGN 1.50": "korau naira ɗaya da kobo hamsin",
        "NGN −1.50": "korau naira ɗaya da kobo hamsin",
        "−₦0.01": "korau kobo ɗaya",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source

    for unsupported in (
        "+5%",
        "+NGN 1.50",
        "-NGN −1.50",
        "NGN +1.50",
        "-5-6",
        "01.5",
        "1,5",
        "1,234",
    ):
        assert normalize(unsupported) == unsupported, unsupported

    assert normalize("9e3") == "tara sau goma zuwa ikon uku"


def test_hausa_text_normalizer_passes_decimals_and_percentages_through() -> None:
    """Keep supported numeric tokens whole through transcript normalization."""
    normalize = HausaTextNormalizer()
    assert normalize("1.05") == "ɗaya da digo sifiri biyar"
    assert normalize("-1.5") == "korau ɗaya da digo biyar"
    assert normalize("-NGN 1.50") == "korau naira ɗaya da kobo hamsin"
    assert normalize("NGN −1.50") == "korau naira ɗaya da kobo hamsin"
    assert normalize("97.5%") == "kashi casa in da bakwai da digo biyar cikin ɗari"
    assert normalize("1000000") == "miliyan ɗaya"


def test_hausa_digits_to_words_supports_million_and_billion_scales() -> None:
    """Compose sourced Hausa million and billion words in descending order."""
    normalize = HausaDigitsToWordsNumberNormalizer()
    cases = {
        "1000000": "miliyan ɗaya",
        "1234567": (
            "miliyan ɗaya da dubu ɗari biyu da talatin da huɗu "
            "da ɗari biyar da sittin da bakwai"
        ),
        "1000000000": "biliyan ɗaya",
        "1234567890": (
            "biliyan ɗaya da miliyan ɗari biyu da talatin da huɗu "
            "da dubu ɗari biyar da sittin da bakwai "
            "da ɗari takwas da casa’in"
        ),
        "999999999999": (
            "biliyan ɗari tara da casa’in da tara da miliyan "
            "ɗari tara da casa’in da tara da dubu ɗari tara da "
            "casa’in da tara da ɗari tara da casa’in da tara"
        ),
        "NGN 1,000,000.05": "naira miliyan ɗaya da kobo biyar",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source

    assert normalize("1000000.5") == "miliyan ɗaya da digo biyar"
    assert normalize("1,000,000,000,000") == "1,000,000,000,000"


def test_hausa_explicit_ghana_cedi_amounts() -> None:
    """Use Ghana-specific cedi markers and Hausa currency vocabulary."""
    normalize = HausaDigitsToWordsNumberNormalizer()
    cases = {
        "GHS 1": "sidi na Ghana ɗaya",
        "GH¢ 2": "sidi na Ghana biyu",
        "GH₵1.50": "sidi na Ghana ɗaya da kwabo hamsin",
        "0.05 GHS": "kwabo biyar",
        "−GHS 1.01": "korau sidi na Ghana ɗaya da kwabo ɗaya",
        "GHS 0": "sidi na Ghana sifiri",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source

    for unsupported in (
        "+GHS 1.50",
        "GHS +1.50",
        "-GHS −1.50",
        "GHS 01.50",
        "GHS 1.005",
        "GHS 1,50",
    ):
        assert normalize(unsupported) == unsupported, unsupported


def test_hausa_text_normalizer_expands_ghana_cedi_amounts() -> None:
    """Keep marked Ghana cedi amounts intact through text cleanup."""
    assert HausaTextNormalizer()("A farashin: GH¢ 1.50.") == (
        "a farashin sidi na Ghana ɗaya da kwabo hamsin"
    )

    normalize_multilingual = MultilingualTextNormalizer()
    assert normalize_multilingual("GHS 1.50", language="hau") == (
        "sidi na Ghana ɗaya da kwabo hamsin"
    )
