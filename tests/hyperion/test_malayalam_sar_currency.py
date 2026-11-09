"""Malayalam rendering for explicitly identified Saudi riyal amounts."""

from hyperion.text_norm.malayalam_number_normalizer import (
    MalayalamDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.malayalam_text_normalizer import MalayalamTextNormalizer


def test_malayalam_renders_sar_and_two_digit_halala_amounts():
    normalize = MalayalamDigitsToWordsNumberNormalizer()
    examples = {
        "SAR 1": "ഒരു സൗദി റിയാൽ",
        "SAR 900": "തൊള്ളായിരം സൗദി റിയാൽ",
        "SAR 0.60": "അറുപത് ഹലാല",
        "SAR 1.01": "ഒരു സൗദി റിയാൽ ഒരു ഹലാല",
        "−SAR 0.25": "മൈനസ് ഇരുപത്തിയഞ്ച് ഹലാല",
        "+SAR 1.50": "പ്ലസ് ഒരു സൗദി റിയാൽ അൻപത് ഹലാല",
        "SAR 1,234.50": "ആയിരത്തി ഇരുനൂറ്റി മുപ്പത്തി നാല് സൗദി റിയാൽ അൻപത് ഹലാല",
        "SAR 1e3": "ഒന്ന് ഗുണനം പത്തിന്റെ ഘാതം മൂന്ന് സൗദി റിയാൽ",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    assert MalayalamTextNormalizer()("SAR 0.60") == examples["SAR 0.60"]


def test_malayalam_preserves_unsupported_sar_currency_expressions():
    normalize = MalayalamDigitsToWordsNumberNormalizer()
    for source in (
        "SAR 1.234",
        "SAR 01.50",
        "SAR 1,23.50",
        "SAR 1.50%",
        "SR 1.50",
        "﷼1.50",
        "SAR 1e",
    ):
        assert normalize(source) == source
