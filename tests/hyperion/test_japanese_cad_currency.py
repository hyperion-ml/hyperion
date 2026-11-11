"""Japanese rendering of explicitly identified North American dollar amounts.

The CLDR Japanese locale names CAD ``カナダ ドル`` and USD ``米ドル``, and
uses ``CA$`` as CAD's non-narrow symbol. Government sources establish 100 cents
per Canadian and United States dollar.
"""

from hyperion.text_norm.japanese_number_normalizer import (
    JapaneseDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.japanese_text_normalizer import JapaneseTextNormalizer


def test_japanese_digits_to_words_renders_explicit_cad_amounts() -> None:
    normalize = JapaneseDigitsToWordsNumberNormalizer()
    cases = {
        "CAD 0": "零カナダドル",
        "CAD 1": "一カナダドル",
        "2 CAD": "二カナダドル",
        "CA$ 1.50": "一カナダドル五十セント",
        "CAD 0.05": "零カナダドル五セント",
        "−CAD 1.01": "マイナス一カナダドル一セント",
        "+CA$ 1.2": "プラス一カナダドル二十セント",
        "CAD 1,234.05": "千二百三十四カナダドル五セント",
        "CAD 1e3": "一かける十の三乗カナダドル",
        "−1.2×10^-3 CAD": "マイナス一点二かける十のマイナス三乗カナダドル",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source


def test_japanese_digits_to_words_preserves_ambiguous_or_invalid_cad() -> None:
    normalize = JapaneseDigitsToWordsNumberNormalizer()
    for source in (
        "$1.50",
        "CAD 1.005",
        "CAD 01.50",
        "CAD 1,23.50",
        "CAD 1.50%",
        "CAD 1e",
        "CAD 1e3%",
        "USD 1.005",
        "US$ 01.50",
        "$1.50",
    ):
        assert normalize(source) == source


def test_japanese_text_normalizer_converts_cad_before_symbol_cleanup() -> None:
    normalize = JapaneseTextNormalizer()
    assert normalize("CAD 1.50") == "一カナダドル五十セント"
    assert normalize("CA$ 0.05") == "零カナダドル五セント"
    assert normalize("CAD 1e3") == "一かける十の三乗カナダドル"


def test_japanese_digits_to_words_renders_explicit_usd_amounts() -> None:
    normalize = JapaneseDigitsToWordsNumberNormalizer()
    cases = {
        "USD 0": "零米ドル",
        "USD 1": "一米ドル",
        "2 USD": "二米ドル",
        "US$ 1.50": "一米ドル五十セント",
        "USD 0.05": "零米ドル五セント",
        "−USD 1.01": "マイナス一米ドル一セント",
        "+US$ 1.2": "プラス一米ドル二十セント",
        "USD 1e3": "一かける十の三乗米ドル",
        "−1.2×10^-3 USD": "マイナス一点二かける十のマイナス三乗米ドル",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source


def test_japanese_text_normalizer_converts_usd_before_symbol_cleanup() -> None:
    normalize = JapaneseTextNormalizer()
    assert normalize("USD 1.50") == "一米ドル五十セント"
    assert normalize("US$ 0.05") == "零米ドル五セント"
