"""Faroese kr currency disambiguation by explicit locale."""

from hyperion.text_norm.faroese_number_normalizer import (
    FaroeseDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.faroese_text_normalizer import FaroeseTextNormalizer
from hyperion.text_norm.multilingual_text_normalizer import MultilingualTextNormalizer
from hyperion.text_norm.text_normalizer_factory import TextNormalizerFactory


def test_faroese_explicit_dkk_works_without_locale() -> None:
    """Explicit ISO code DKK identifies the currency independently of locale."""
    normalize = FaroeseDigitsToWordsNumberNormalizer()
    assert normalize("DKK 2") == "tvær krónur"


def test_faroese_fok_alias_identifies_local_króna_without_locale() -> None:
    """Accept the unofficial FOK alias for the Faroese króna."""
    normalize = FaroeseDigitsToWordsNumberNormalizer()
    assert normalize("FOK 2") == "tvær krónur"
    assert normalize("1,50 FOK") == "ein króna og fimmti oyru"


def test_faroese_kr_requires_a_faroese_dkk_locale() -> None:
    """Do not assume an ambiguous Nordic ``kr`` marker is DKK."""
    assert FaroeseDigitsToWordsNumberNormalizer()("kr 2") == "kr 2"
    assert (
        FaroeseDigitsToWordsNumberNormalizer(currency_locale="fao-NO")("kr 2") == "kr 2"
    )
    assert (
        FaroeseDigitsToWordsNumberNormalizer(currency_locale="fao-FRO")("kr. 2")
        == "tvær krónur"
    )
    assert (
        FaroeseDigitsToWordsNumberNormalizer(currency_locale="fao-DNK")("2 kr")
        == "tvær krónur"
    )


def test_faroese_factory_passes_country_locale_to_currency_policy() -> None:
    """The CLI factory configures the same locale policy for full text input."""
    normalize = TextNormalizerFactory.create("fao", dialect="fao-FRO")
    assert normalize("kr 2") == "tvær krónur"
    assert FaroeseTextNormalizer()("kr 2") == "kr 2"


def test_faroese_factory_rejects_an_unrelated_country_locale() -> None:
    """Locale validation still requires a Faroese language tag."""
    try:
        TextNormalizerFactory.create("fao", dialect="dan-DK")
    except ValueError:
        pass
    else:
        raise AssertionError("a Danish locale must not configure Faroese output")


def test_faroese_multilingual_cache_keeps_currency_locale_in_configuration() -> None:
    """Cache Faroese normalizers separately when the country locale changes."""
    normalize = MultilingualTextNormalizer()
    assert normalize("kr 2", language="fao") == "kr 2"
    assert normalize("kr 2", language="fao", dialect="fao-FRO") == "tvær krónur"
    assert normalize("kr 2", language="fao") == "kr 2"


def test_multilingual_cache_separates_other_currency_locale_policies() -> None:
    """Do not let one locale's symbol policy leak into another cached normalizer."""
    normalize = MultilingualTextNormalizer()
    assert normalize("kr 20", language="dan") == "kr 20"
    assert normalize("kr 20", language="dan", dialect="dan-DNK") == "tyve kroner"
    assert normalize("kr 20", language="dan") == "kr 20"
    assert normalize("¥100", language="zho", dialect="zh-TW") == "¥100"
    assert normalize("¥100", language="zho", dialect="zh-CN") == "一百元"
    assert normalize("¥100", language="zho", dialect="zh-TW") == "¥100"
    assert normalize("kr 20", language="nob") == "kr 20"
    assert normalize("kr 20", language="nob", dialect="nob-NOR") == "tjue kroner"
    assert normalize("kr 20", language="nob") == "kr 20"
