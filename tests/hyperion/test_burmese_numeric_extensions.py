"""Sourced Burmese signs, decimal readings, percentages, and kyat amounts."""

from hyperion.text_norm.burmese_number_normalizer import (
    BurmeseDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.burmese_text_normalizer import BurmeseTextNormalizer


def test_burmese_sign_and_decimal_readings():
    normalize = BurmeseDigitsToWordsNumberNormalizer()

    # AsiaPearl's Burmese mathematics lesson gives အနုတ် နှစ် for -2 and
    # reads 34.345 as 34 ဒသမ 3 4 5.
    assert normalize("-2") == "အနုတ် နှစ်"
    assert normalize("−2") == "အနုတ် နှစ်"
    assert normalize("+2") == "အပေါင်း နှစ်"
    assert normalize("34.345") == "သုံးဆယ့်လေး ဒသမ သုံး လေး ငါး"
    assert normalize("0.05") == "သုည ဒသမ သုည ငါး"
    assert normalize("1,234") == normalize("1234")


def test_burmese_percentages_use_sourced_postposed_term():
    normalize = BurmeseDigitsToWordsNumberNormalizer()

    # The lesson gives 60% and 95.5% with the postposed ရာခိုင်နှုန်း.
    assert normalize("60%") == "ခြောက်ဆယ် ရာခိုင်နှုန်း"
    assert normalize("95.5%") == "ကိုးဆယ့်ငါး ဒသမ ငါး ရာခိုင်နှုန်း"


def test_burmese_explicit_mmk_amounts_use_kyat_word_order():
    normalize = BurmeseDigitsToWordsNumberNormalizer()

    # A Burmese lesson writes the number phrase before ကျပ် in a price example.
    assert normalize("MMK 123") == "ရာ့နှစ်ဆယ့်သုံး ကျပ်"
    assert normalize("123 ကျပ်") == "ရာ့နှစ်ဆယ့်သုံး ကျပ်"
    assert normalize("-MMK 123") == "အနုတ် ရာ့နှစ်ဆယ့်သုံး ကျပ်"
    assert normalize("+MMK 123") == "အပေါင်း ရာ့နှစ်ဆယ့်သုံး ကျပ်"


def test_burmese_scaled_mmk_amounts_expand_exactly_to_kyat_and_pya():
    normalize = BurmeseDigitsToWordsNumberNormalizer()

    assert normalize("MMK 1.5 သန်း") == "တစ်သန်း ငါးသိန်း ကျပ်"
    assert normalize("1.5 သန်း ကျပ်") == "တစ်သန်း ငါးသိန်း ကျပ်"
    assert normalize("-MMK 1.5 သန်း") == "အနုတ် တစ်သန်း ငါးသိန်း ကျပ်"
    assert (
        normalize("MMK 1.2345 သန်း")
        == "တစ်သန်း နှစ်သိန်း သုံးသောင်း လေးထောင့် ငါးရာ ကျပ်"
    )
    assert normalize("MMK 1.00001 သောင်း") == "သောင်း ကျပ် ဆယ် ပြား"


def test_burmese_preserves_unsupported_scaled_currency_as_a_unit():
    normalize = BurmeseDigitsToWordsNumberNormalizer()

    assert normalize("MMK 1.2345678 သောင်း") == "MMK 1.2345678 သောင်း"
    assert normalize("1.5 သန်း") == "တစ် ဒသမ ငါး သန်း"
    assert normalize("USD 1.5 သန်း") == "USD 1.5 သန်း"


def test_burmese_keeps_unsupported_or_ambiguous_numeric_forms():
    normalize = BurmeseDigitsToWordsNumberNormalizer()

    assert normalize("MMK 1.50") == "တစ် ကျပ် ငါးဆယ် ပြား"
    assert normalize("MMK 1,00") == "MMK 1,00"
    assert normalize("USD 123") == "USD 123"
    assert normalize("001") == "001"
    assert normalize("2024-01-02") == "2024-01-02"
    assert normalize("12:30") == "12:30"
    assert normalize("2/3") == "2/3"
    assert normalize("2e3") == "နှစ် မြှောက် ဆယ် သုံးထပ်"


def test_burmese_text_normalizer_admits_supported_numeric_forms():
    normalize = BurmeseTextNormalizer()
    assert normalize("အနုတ် ၂၊ ၃၄.၃၄၅၊ ၆၀%၊ MMK 123") == (
        "အနုတ် နှစ် သုံးဆယ့်လေး ဒသမ သုံး လေး ငါး "
        "ခြောက်ဆယ် ရာခိုင်နှုန်း ရာ့နှစ်ဆယ့်သုံး ကျပ်"
    )
    assert normalize("MMK 1.5 သန်း") == "တစ်သန်း ငါးသိန်း ကျပ်"
