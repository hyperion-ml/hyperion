"""Malayalam rendering for explicit Kuwaiti and Bahraini dinars."""

from hyperion.text_norm.malayalam_number_normalizer import (
    MalayalamDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.malayalam_text_normalizer import MalayalamTextNormalizer


def test_malayalam_renders_kwd_and_bhd_with_exact_fils_precision():
    normalize = MalayalamDigitsToWordsNumberNormalizer()
    examples = {
        "KWD 1": "ഒരു കുവൈറ്റി ദിനാർ",
        "KWD 1.005": "ഒരു കുവൈറ്റി ദിനാർ അഞ്ച് ഫിൽസ്",
        "KWD 0.001": "ഒരു ഫിൽസ്",
        "KWD 0.010": "പത്ത് ഫിൽസ്",
        "KWD 1,000.250": "ആയിരം കുവൈറ്റി ദിനാർ ഇരുനൂറ്റി അൻപത് ഫിൽസ്",
        "−KWD 2.500": "മൈനസ് രണ്ട് കുവൈറ്റി ദിനാർ അഞ്ഞൂറ് ഫിൽസ്",
        "+KWD 1.500": "പ്ലസ് ഒരു കുവൈറ്റി ദിനാർ അഞ്ഞൂറ് ഫിൽസ്",
        "BHD 1": "ഒരു ബഹ്റൈനി ദിനാർ",
        "BHD 1.001": "ഒരു ബഹ്റൈനി ദിനാർ ഒരു ഫിൽസ്",
        "BHD 0.000": "പൂജ്യം ബഹ്റൈനി ദിനാർ",
        "1.005 BHD": "ഒരു ബഹ്റൈനി ദിനാർ അഞ്ച് ഫിൽസ്",
        "BHD 1e3": "ഒന്ന് ഗുണനം പത്തിന്റെ ഘാതം മൂന്ന് ബഹ്റൈനി ദിനാർ",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    assert MalayalamTextNormalizer()("ഫീസ് KWD 0.001") == "ഫീസ് ഒരു ഫിൽസ്"


def test_malayalam_preserves_unsupported_kwd_and_bhd_amounts_atomically():
    normalize = MalayalamDigitsToWordsNumberNormalizer()
    for source in (
        "KWD 1.0001",
        "BHD 1.0000",
        "KWD 01.500",
        "BHD 1,23.500",
        "BHD 1.500%",
        "KWD 1e",
    ):
        assert normalize(source) == source
