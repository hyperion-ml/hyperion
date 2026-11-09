"""Malayalam rendering for explicit Omani rial amounts."""

from hyperion.text_norm.malayalam_number_normalizer import (
    MalayalamDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.malayalam_text_normalizer import MalayalamTextNormalizer


def test_malayalam_renders_omr_with_exact_baisa_precision():
    normalize = MalayalamDigitsToWordsNumberNormalizer()
    examples = {
        "OMR 1": "ഒരു ഒമാനി റിയാൽ",
        "OMR 2": "രണ്ട് ഒമാനി റിയാൽ",
        "OMR 1.5": "ഒരു ഒമാനി റിയാൽ അഞ്ഞൂറ് ബൈസ",
        "OMR 0.1": "നൂറ് ബൈസ",
        "OMR 0.200": "ഇരുന്നൂറ് ബൈസ",
        "OMR 0.001": "ഒരു ബൈസ",
        "OMR 0.000": "പൂജ്യം ഒമാനി റിയാൽ",
        "OMR 1.250": "ഒരു ഒമാനി റിയാൽ ഇരുനൂറ്റി അൻപത് ബൈസ",
        "OMR ൧.൫": "ഒരു ഒമാനി റിയാൽ അഞ്ഞൂറ് ബൈസ",
        "−OMR 1.000": "മൈനസ് ഒരു ഒമാനി റിയാൽ",
        "+OMR 1.500": "പ്ലസ് ഒരു ഒമാനി റിയാൽ അഞ്ഞൂറ് ബൈസ",
        "OMR 1,000.005": "ആയിരം ഒമാനി റിയാൽ അഞ്ച് ബൈസ",
        "OMR 1e3": "ഒന്ന് ഗുണനം പത്തിന്റെ ഘാതം മൂന്ന് ഒമാനി റിയാൽ",
        "−OMR 2.5×10^-2": (
            "മൈനസ് രണ്ട് ദശാംശം അഞ്ച് ഗുണനം പത്തിന്റെ ഘാതം മൈനസ് രണ്ട് " "ഒമാനി റിയാൽ"
        ),
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    assert MalayalamTextNormalizer()("OMR 1.5") == examples["OMR 1.5"]


def test_malayalam_preserves_unsupported_omr_amounts_atomically():
    normalize = MalayalamDigitsToWordsNumberNormalizer()
    for source in (
        "OMR 1.2345",
        "OMR 01.500",
        "OMR 1,23.500",
        "OMR 1.000%",
        "OMR 1e",
    ):
        assert normalize(source) == source
