"""Source-backed numeric expression regressions for Modern Khalkha Mongolian."""

from hyperion.text_norm.mongolian_number_normalizer import (
    MongolianDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.mongolian_text_normalizer import MongolianTextNormalizer


def test_mongolian_decimals_follow_tufs_fractional_readings() -> None:
    """Check TUFS's comma-decimal denominator forms and retained precision."""
    normalize = MongolianDigitsToWordsNumberNormalizer()
    # Tokyo University of Foreign Studies, Mongolian Grammar 081, examples
    # 0,5; 0,46; 0,271; and 6,38.
    examples = {
        "0,5": "ноль аравны тав",
        "0,46": "ноль зууны дөчин зургаа",
        "0,271": "ноль мянганы хоёр зуун далан нэг",
        "6,38": "зургаан бүхэл зууны гучин найм",
        "6,038": "зургаан бүхэл мянганы гучин найм",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected


def test_mongolian_signed_numbers_use_positive_and_negative_readings() -> None:
    """Check sign words against Mongolian educational reading guidance."""
    normalize = MongolianDigitsToWordsNumberNormalizer()
    # The Mongolian teacher guide says thermometer readings with − are read
    # as ``сөрөг`` and positive readings as ``эерэг``.
    assert normalize("-5") == "сөрөг тав"
    assert normalize("−5") == "сөрөг тав"
    assert normalize("+5") == "эерэг тав"
    assert normalize("-6,38") == "сөрөг зургаан бүхэл зууны гучин найм"


def test_mongolian_percentages_use_the_local_percent_word() -> None:
    """Render percentages with the standard Mongolian word ``хувь``."""
    normalize = MongolianDigitsToWordsNumberNormalizer()
    assert normalize("25%") == "хорин таван хувь"
    assert normalize("12,5%") == "арван хоёр бүхэл аравны таван хувь"
    assert normalize("−25％") == "сөрөг хорин таван хувь"


def test_mongolian_currency_and_scientific_expressions_keep_exact_values() -> None:
    """Cover MNT minor units, explicit CNY, and signed scientific exponents."""
    normalize = MongolianDigitsToWordsNumberNormalizer()
    assert normalize("MNT 123,45") == ("зуун хорин гурван төгрөг дөчин таван мөнгө")
    assert normalize("−₮0,05") == "сөрөг тэг төгрөг таван мөнгө"
    assert normalize("CNY 5") == "таван Хятадын юань"
    assert normalize("1e-3") == "нэг үржих аравын сөрөг гурав зэрэг"
    assert normalize("+2×10^+3") == ("эерэг хоёр үржих аравын эерэг гурав зэрэг")


def test_mongolian_preserves_unsupported_precision_and_ambiguous_currency() -> None:
    """Do not partially rewrite ambiguous or unsupported numeric syntax."""
    normalize = MongolianDigitsToWordsNumberNormalizer()
    for source in ("2,1234", "2024-11-05", "¥5", "MNT 1,234"):
        assert normalize(source) == source


def test_mongolian_text_pipeline_keeps_supported_numeric_expressions() -> None:
    """Exercise the digit-to-word behavior through the public text normalizer."""
    normalize = MongolianTextNormalizer()
    assert normalize("−5 хэм, 0,5%, MNT 123,45") == (
        "сөрөг тав хэм ноль аравны таван хувь "
        "зуун хорин гурван төгрөг дөчин таван мөнгө"
    )
