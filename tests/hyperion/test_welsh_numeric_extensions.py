"""Researched Welsh signed, decimal, percent, and GBP examples."""

from hyperion.text_norm.welsh_number_normalizer import (
    WelshDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.welsh_text_normalizer import WelshTextNormalizer


def test_welsh_signed_decimal_and_percentage_rendering():
    normalize = WelshDigitsToWordsNumberNormalizer()

    # Welsh Government's style guide specifies 20.15 y cant as
    # "dau ddeg pwynt un pump y cant".
    assert normalize("20.15%") == "dau ddeg pwynt un pump y cant"
    assert normalize("20.15") == "dau ddeg pwynt un pump"
    assert normalize("5%") == "pump y cant"
    assert normalize("−5") == "minws pump"
    assert normalize("-0.05%") == "minws sero pwynt sero pump y cant"


def test_welsh_explicit_gbp_uses_pounds_and_pence():
    normalize = WelshDigitsToWordsNumberNormalizer()

    # Modern Welsh: A Comprehensive Grammar gives £4.83 as
    # "pedair punt wythdeg tair ceiniog" and documents feminine agreement.
    assert normalize("£4.83") == "pedair punt wyth deg tair ceiniog"
    assert normalize("GBP 1.50") == "un bunt pum deg ceiniog"
    assert normalize("-£2.05") == "minws dwy bunt pum ceiniog"
    assert normalize("£1.00") == "un bunt"
    assert normalize("GBP 11") == "un deg un o bunnoedd"


def test_welsh_scaled_gbp_supports_validated_larger_integer_coefficients():
    normalize = WelshDigitsToWordsNumberNormalizer()

    # Welsh Government publications attest £36 million and the official style
    # guide explicitly uses numeral coefficients with miliwn and biliwn.
    assert normalize("£36 million") == "tri deg chwe miliwn o bunnoedd"
    assert normalize("−GBP 36 miliwn") == "minws tri deg chwe miliwn o bunnoedd"
    assert normalize("36 biliwn GBP") == "tri deg chwech biliwn o bunnoedd"
    assert normalize("£999999 biliwn") == "£999999 biliwn"
    assert normalize("£036 million") == "£036 million"


def test_welsh_scaled_gbp_decimals_expand_only_to_exact_whole_pounds():
    normalize = WelshDigitsToWordsNumberNormalizer()

    # Welsh Government material independently attests £1.4 million and
    # £1.4 miliwn notation; expansion uses exact scaling, never float math.
    assert normalize("£1.4 million") == "miliwn pedair cant mil o bunnoedd"
    assert normalize("GBP 0.5 miliwn") == "pum cant mil o bunnoedd"
    assert normalize("£1.25 billion") == ("biliwn dwy gant pum deg miliwn o bunnoedd")
    assert normalize("£1.0000001 million") == "£1.0000001 million"
    assert normalize("£1,4 million") == "£1,4 million"


def test_welsh_numeric_extensions_preserve_ambiguous_or_unsupported_forms():
    normalize = WelshDigitsToWordsNumberNormalizer()

    assert normalize("+5") == "plws pump"
    assert normalize("£1.005") == "£1.005"
    assert normalize("USD 5") == "USD 5"
    assert normalize("001") == "001"
    assert normalize("2020-01-02") == "2020-01-02"
    assert normalize("2e3") == "dau gwaith deg i'r pŵer tri"


def test_welsh_text_normalizer_runs_numeric_extensions_before_cleanup():
    normalize = WelshTextNormalizer()
    assert normalize("Mae'n costio £4.83 neu 20.15%.") == (
        "mae n costio pedair punt wyth deg tair ceiniog neu "
        "dau ddeg pwynt un pump y cant"
    )
