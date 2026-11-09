"""Japanese rendering of explicitly identified Canadian dollar amounts.

The CLDR Japanese locale names CAD ``カナダ ドル`` and uses ``CA$`` as its
non-narrow symbol. Canada.ca documents 100 cents per Canadian dollar.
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
    ):
        assert normalize(source) == source


def test_japanese_text_normalizer_converts_cad_before_symbol_cleanup() -> None:
    normalize = JapaneseTextNormalizer()
    assert normalize("CAD 1.50") == "一カナダドル五十セント"
    assert normalize("CA$ 0.05") == "零カナダドル五セント"
    assert normalize("CAD 1e3") == "一かける十の三乗カナダドル"
