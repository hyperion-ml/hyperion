"""Source-backed Somali Somaliland-shilling whole-unit normalization.

The University of Gothenburg's *Beginner's Somali Grammar* gives ``shan
shilin`` (“five shillings”) in an example sentence. Somaliland's official
banking site identifies the Somaliland Shilling as SLSH, and a Somaliland
legal text uses ``shilin Somaliland`` in a monetary amount. The renderer
combines these forms and deliberately leaves decimal amounts unchanged because
no current Somali subdivision reading has been validated for SLSH.
"""

from hyperion.text_norm.somali_number_normalizer import (
    SomaliDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.somali_text_normalizer import SomaliTextNormalizer


def test_somali_explicit_sls_currency_uses_sourced_whole_unit_phrase() -> None:
    normalize = SomaliDigitsToWordsNumberNormalizer()
    assert normalize("SLSH 1") == "hal shilin Somaliland"
    assert normalize("2 SLSH") == "laba shilin Somaliland"
    assert normalize("SLSH 5") == "shan shilin Somaliland"
    assert normalize("SLSH 10000000") == "toban milyan oo shilin Somaliland ah"
    assert normalize("SLSH −2") == "taban laba shilin Somaliland"


def test_somali_sls_currency_preserves_unsupported_subunits_and_symbols() -> None:
    normalize = SomaliDigitsToWordsNumberNormalizer()
    for text in ("SLSH 1.50", "SLSH 2%", "$2"):
        assert normalize(text) == text


def test_somali_text_normalizer_expands_sls_currency() -> None:
    normalize = SomaliTextNormalizer()
    assert normalize("Qiimuhu waa SLSH 2!") == "qiimuhu waa laba shilin Somaliland"
