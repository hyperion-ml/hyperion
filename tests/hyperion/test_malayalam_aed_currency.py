"""Tests for Malayalam rendering of explicitly identified UAE dirhams."""

from hyperion.text_norm.malayalam_number_normalizer import (
    MalayalamDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.malayalam_text_normalizer import MalayalamTextNormalizer


def test_malayalam_explicit_aed_amounts():
    normalize = MalayalamDigitsToWordsNumberNormalizer()

    assert normalize("AED 3") == "മൂന്ന് യുണൈറ്റഡ് അറബ് എമിറേറ്റ്സ് ദിർഹം"
    assert normalize("+AED 1") == "പ്ലസ് ഒരു യുണൈറ്റഡ് അറബ് എമിറേറ്റ്സ് ദിർഹം"
    assert normalize("1.50 AED") == ("ഒരു യുണൈറ്റഡ് അറബ് എമിറേറ്റ്സ് ദിർഹം അൻപത് ഫിൽസ്")
    assert normalize("AED 0.50") == (
        "പൂജ്യം യുണൈറ്റഡ് അറബ് എമിറേറ്റ്സ് ദിർഹം അൻപത് ഫിൽസ്"
    )
    assert normalize("−AED 1.01") == (
        "മൈനസ് ഒരു യുണൈറ്റഡ് അറബ് എമിറേറ്റ്സ് ദിർഹം ഒരു ഫിൽസ്"
    )
    assert normalize("AED 1e3") == (
        "ഒന്ന് ഗുണനം പത്തിന്റെ ഘാതം മൂന്ന് യുണൈറ്റഡ് അറബ് എമിറേറ്റ്സ് ദിർഹം"
    )


def test_malayalam_preserves_unsupported_or_ambiguous_aed_forms():
    normalize = MalayalamDigitsToWordsNumberNormalizer()

    for text in (
        "AED 01.50",
        "AED 1.005",
        "AED 1,23",
        "AED 01e3",
        "AED 1e3%",
    ):
        assert normalize(text) == text


def test_malayalam_text_normalizer_keeps_aed_amount_together():
    assert MalayalamTextNormalizer()("AED 3.50") == (
        "മൂന്ന് യുണൈറ്റഡ് അറബ് എമിറേറ്റ്സ് ദിർഹം അൻപത് ഫിൽസ്"
    )
