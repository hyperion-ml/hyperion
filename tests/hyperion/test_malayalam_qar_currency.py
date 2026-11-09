"""Malayalam rendering for explicitly identified Qatari riyal amounts."""

from hyperion.text_norm.malayalam_number_normalizer import (
    MalayalamDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.malayalam_text_normalizer import MalayalamTextNormalizer


def test_malayalam_renders_qar_and_dirham_amounts():
    normalize = MalayalamDigitsToWordsNumberNormalizer()
    examples = {
        "QAR 1": "ഒരു ഖത്തർ റിയാൽ",
        "QAR 2": "രണ്ട് ഖത്തർ റിയാൽ",
        "QAR 0.50": "അൻപത് ദിർഹം",
        "QAR 1.01": "ഒരു ഖത്തർ റിയാൽ ഒരു ദിർഹം",
        "−QAR 0.25": "മൈനസ് ഇരുപത്തിയഞ്ച് ദിർഹം",
        "+QAR 1.50": "പ്ലസ് ഒരു ഖത്തർ റിയാൽ അൻപത് ദിർഹം",
        "QAR 1,234.50": "ആയിരത്തി ഇരുനൂറ്റി മുപ്പത്തി നാല് ഖത്തർ റിയാൽ അൻപത് ദിർഹം",
        "QAR ൧.൫": "ഒരു ഖത്തർ റിയാൽ അൻപത് ദിർഹം",
        "QR 1.50": "ഒരു ഖത്തർ റിയാൽ അൻപത് ദിർഹം",
        "QAR 1.2E+3": (
            "ഒന്ന് ദശാംശം രണ്ട് ഗുണനം പത്തിന്റെ ഘാതം പ്ലസ് മൂന്ന് ഖത്തർ റിയാൽ"
        ),
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    assert MalayalamTextNormalizer()("QAR 0.50") == examples["QAR 0.50"]


def test_malayalam_preserves_unsupported_qar_currency_expressions():
    normalize = MalayalamDigitsToWordsNumberNormalizer()
    for source in (
        "QAR 1.234",
        "QAR 01.50",
        "QAR 1,23.50",
        "QAR 1.50%",
        "ر.ق 1.50",
        "QAR 1e",
    ):
        assert normalize(source) == source
