"""Regression examples for base and English normalizer review findings."""

import pytest

from hyperion.text_norm import BasicTextNormalizer, EnglishTextNormalizer
from hyperion.text_norm.base_number_normalizer import BaseNumberNormalizer
from hyperion.text_norm.catalan_number_normalizer import (
    CatalanDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.english_number_normalizers import (
    EnglishDigitsToWordsNumberNormalizer,
    EnglishWordToDigitsNumberNormalizer,
)
from hyperion.text_norm.french_number_normalizer import (
    FrenchDigitsToWordsNumberNormalizer,
)


@pytest.mark.parametrize(
    "normalizer_class", [BasicTextNormalizer, EnglishTextNormalizer]
)
@pytest.mark.parametrize(
    "text, expected",
    [
        ("word[noise]word", "word word"),
        ("word(noise)word", "word word"),
        ("a(b(c)d)e", "a e"),
        ("a[noise <nested>]b", "a b"),
        ("a()b", "a b"),
        ("［noise］ hello", "hello"),
        ("\n\t hello\n", "hello"),
    ],
)
def test_annotations_and_whitespace_do_not_corrupt_word_boundaries(
    normalizer_class, text, expected
):
    assert normalizer_class()(text) == expected


def test_annotation_options_and_mismatched_delimiters():
    normalize = BasicTextNormalizer(remove_punctuation=False, remove_symbols=False)
    assert normalize("a[noise>b") == "a[noise>b"
    assert normalize("a(b(c)d") == "a(b(c)d"
    preserve = BasicTextNormalizer(
        remove_bracketed_content=False,
        remove_parenthesized_content=False,
        remove_punctuation=False,
    )
    assert preserve("a[noise](more)b") == "a[noise](more)b"


def test_kept_characters_are_exempt_from_diacritic_transliteration():
    normalize = BasicTextNormalizer(remove_diacritics=True)
    assert normalize._normalize_unicode_text("ø ł é", keep="øł") == "ø ł e"
    assert BasicTextNormalizer(remove_diacritics=True, lowercase=False)("Þ Ø Æ Ð") == (
        "TH O AE D"
    )


def test_english_replacements_do_not_change_unrelated_words():
    normalize = EnglishTextNormalizer()
    assert normalize("hi-fi sci-fi wi-fi") == "hi fi sci fi wifi"
    assert normalize("colour, colours. colour-coded!") == "color colors color coded"
    assert EnglishTextNormalizer(remove_punctuation=False)("say 'n't'") == "say 'n't'"
    assert EnglishTextNormalizer(remove_punctuation=False)(
        "John's book; he's here."
    ) == ("john's book; he is here.")
    assert normalize("John's been here.") == "john has been here"


def test_conflicting_number_directions_raise_value_error():
    with pytest.raises(ValueError, match="mutually exclusive"):
        EnglishTextNormalizer(standardize_numbers_words_to_digits=True, standardize_numbers_digits_to_words=True)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("one dollar", "$1"),
        ("$1", "$1"),
        ("1.25", "1.25"),
        ("one point two five", "1.25"),
        ("$012", "$012"),
        ("$0.1", "¢10"),
        ("$0.01", "¢1"),
        ("£0.12", "£0.12"),
        ("ninth", "9th"),
        ("twenty-one", "21"),
        ("twenty-first", "21st"),
        ("twenty‑one", "21"),
        ("twenty‐one", "21"),
        ("one and a half", "1.5"),
        ("and a half", "and a half"),
        ("one thousand million", "1000000000"),
        ("two million million", "2000000000000"),
        ("two thousand three hundred million", "2300000000"),
        ("two billion three hundred million", "2300000000"),
        ("one million two hundred thousand", "1200000"),
        ("one thousand millionth", "1000000000th"),
    ],
)
def test_forward_numbers_preserve_numeric_value_and_standard_spelling(text, expected):
    assert EnglishWordToDigitsNumberNormalizer()(text) == expected


def test_currency_postprocessing_requires_a_literal_decimal_point():
    normalize = EnglishWordToDigitsNumberNormalizer()
    assert normalize.postprocess("$0x12") == "$0x12"
    assert normalize.postprocess("$0.123") == "$0.123"
    assert normalize.postprocess("$2 and ¢7") == "$2.07"


@pytest.mark.parametrize(
    "normalizer_class",
    [EnglishWordToDigitsNumberNormalizer, EnglishDigitsToWordsNumberNormalizer],
)
@pytest.mark.parametrize(
    "text",
    ["1,2", "$12,50", "12:30", "2024-01-02", "1.2.3", "1,234.5,678"],
)
def test_ambiguous_or_unsupported_numeric_forms_are_not_partially_converted(
    normalizer_class, text
):
    assert normalizer_class()(text) == text
    assert EnglishTextNormalizer()(text) == text


def test_grouping_is_validated_before_commas_are_removed():
    normalize = EnglishWordToDigitsNumberNormalizer()
    assert normalize("1,234,567") == "1234567"
    assert normalize("$1,234.50") == "$1234.50"
    assert normalize("1234,567") == "1234,567"


def test_reverse_numbers_use_standard_ordinals_and_currency_agreement():
    normalize = EnglishDigitsToWordsNumberNormalizer()
    assert normalize("9th") == "ninth"
    assert normalize("$1") == "one dollar"
    assert normalize("$١") == "one dollar"
    assert normalize("$12") == "twelve dollars"
    assert normalize("$1.25") == "one dollar and twenty five cents"
    assert normalize("70 000") == "seventy thousand"


@pytest.mark.parametrize(
    "text, expected",
    [
        ("€1", "one euro"),
        ("€12", "twelve euros"),
        ("£1", "one pound"),
        ("£12", "twelve pounds"),
        ("1€", "one euro"),
        ("12€", "twelve euros"),
        ("1£", "one pound"),
        ("12£", "twelve pounds"),
        ("€ 12", "twelve euros"),
        ("12 €", "twelve euros"),
        ("£ 12", "twelve pounds"),
        ("12 £", "twelve pounds"),
        ("$ 1", "one dollar"),
        ("1 $", "one dollar"),
        ("€1.25", "one euro and twenty five cents"),
        ("£1.00", "one pound"),
        ("€1001", "one thousand one euros"),
        ("£1,000", "one thousand pounds"),
        ("€ 1,234.50", "one thousand two hundred thirty four euros and fifty cents"),
        ("£12,50", "£12,50"),
        ("-€12", "minus twelve euros"),
        ("£-12", "minus twelve pounds"),
    ],
)
def test_euro_pound_and_dollar_expansion(text, expected):
    assert EnglishDigitsToWordsNumberNormalizer()(text) == expected


def test_currency_spacing_does_not_merge_distinct_amounts():
    assert EnglishDigitsToWordsNumberNormalizer()("€12 £ 10 $ 1") == (
        "twelve euros ten pounds one dollar"
    )
    assert EnglishWordToDigitsNumberNormalizer()("€ 12 £ 10 $ 1") == "€12 £10 $1"


def test_euro_and_pound_text_normalization_in_both_directions():
    assert EnglishTextNormalizer()("I owe £12 and €1.") == (
        "i owe twelve pounds and one euro"
    )
    forward = EnglishTextNormalizer(
        standardize_numbers_words_to_digits=True, standardize_numbers_digits_to_words=False
    )
    assert forward("one euro and twelve pounds.") == "€1 and £12"


def test_reverse_supported_integer_range_round_trips_to_canonical_values():
    forward = EnglishWordToDigitsNumberNormalizer()
    reverse = EnglishDigitsToWordsNumberNormalizer()
    for value in range(1001):
        expected = "one" if value == 1 else str(value)
        assert forward(reverse(str(value))) == expected, value


@pytest.mark.parametrize("text", ["000", "001", "٠٠١", "12 345", "70 000 000"])
def test_digit_sequences_and_unsupported_grouping_are_preserved(text):
    assert EnglishWordToDigitsNumberNormalizer()(text) == text
    assert EnglishDigitsToWordsNumberNormalizer()(text) == text


def test_english_digit_output_preserves_currency_and_decimals_around_one():
    normalize = EnglishTextNormalizer(
        standardize_numbers_words_to_digits=True, standardize_numbers_digits_to_words=False
    )
    assert normalize("one dollar, one point two five.") == "$1 1.25"


def test_number_protection_does_not_collide_with_existing_private_use_text():
    text = "\ue000\ue100\ue001 -12 $50 12:30"
    protected, originals = BaseNumberNormalizer.protect_unsupported_numbers(text)
    assert originals == ["-12", "$50", "12:30"]
    assert BaseNumberNormalizer.restore_protected_numbers(protected, originals) == text
    # Each marker survives character splitting and Unicode normalization.
    assert all(len(marker) == 1 for marker in originals.markers)
    assert all(marker not in text for marker in originals.markers)
    split = BasicTextNormalizer(split_chars=True)(protected)
    assert "-12" in BaseNumberNormalizer.restore_protected_numbers(split, originals)


def test_legacy_number_restoration_does_not_recursively_replace_original_text():
    text = "\ue000\ue100\ue001 \ue000\ue101\ue001"
    originals = ["\ue000\ue101\ue001", "-2"]
    assert BaseNumberNormalizer.restore_protected_numbers(text, originals) == (
        "\ue000\ue101\ue001 -2"
    )


def test_base_protection_preserves_leading_decimals_and_currency_sign_order():
    text = ".5 -$12 $-13 -12 $ 50 −12 ֏50; 50֏; ١٢٫٥ ١٬٢٣٤ ١٬٢٣٤٫٥"
    protected, originals = BaseNumberNormalizer.protect_unsupported_numbers(text)
    assert originals == [
        ".5",
        "-$12",
        "$-13",
        "-12",
        "$ 50",
        "−12",
        "֏50",
        "50֏",
        "١٢٫٥",
        "١٬٢٣٤",
        "١٬٢٣٤٫٥",
    ]
    assert BaseNumberNormalizer.restore_protected_numbers(protected, originals) == text


def test_base_protection_preserves_scientific_notation_as_a_whole_expression():
    text = (
        "1e3 1E+3 -1.25e-4 2x10^3 2 × 10³ 2 × 10⁻³ 2×10⁺³ 2·10^3 "
        "1e3.4 $1.2e+3 1e3% 2×10^3 €"
    )
    protected, originals = BaseNumberNormalizer.protect_unsupported_numbers(text)
    assert originals == [
        "1e3",
        "1E+3",
        "-1.25e-4",
        "2x10^3",
        "2 × 10³",
        "2 × 10⁻³",
        "2×10⁺³",
        "2·10^3",
        "1e3.4",
        "$1.2e+3",
        "1e3%",
        "2×10^3 €",
    ]
    assert BaseNumberNormalizer.restore_protected_numbers(protected, originals) == text


@pytest.mark.parametrize(
    "normalizer_path",
    [
        "hyperion.text_norm.spanish_text_normalizer.SpanishTextNormalizer",
        "hyperion.text_norm.french_text_normalizer.FrenchTextNormalizer",
    ],
)
@pytest.mark.parametrize(
    "text",
    [
        "1e-",
        "1e3.4",
        "$1.2e+3",
        "2×10^+",
        "2×10^3 €",
    ],
)
def test_non_english_text_normalizers_preserve_scientific_notation(
    normalizer_path, text
):
    from importlib import import_module

    module_name, class_name = normalizer_path.rsplit(".", 1)
    normalizer_class = getattr(import_module(module_name), class_name)
    assert normalizer_class()(text) == text


@pytest.mark.parametrize(
    ("normalizer_path", "expected"),
    [
        (
            "hyperion.text_norm.spanish_text_normalizer.SpanishTextNormalizer",
            "uno por diez elevado a tres por ciento",
        ),
        (
            "hyperion.text_norm.french_text_normalizer.FrenchTextNormalizer",
            "un fois dix puissance trois pour cent",
        ),
    ],
)
def test_non_english_text_normalizers_expand_supported_scientific_percentages(
    normalizer_path, expected
):
    """Expand documented scientific percentages in Spanish and French."""
    from importlib import import_module

    module_name, class_name = normalizer_path.rsplit(".", 1)
    normalizer_class = getattr(import_module(module_name), class_name)
    assert normalizer_class()("1e3%") == expected


def test_all_non_english_text_normalizers_preserve_unsupported_numeric_syntax():
    """Keep date, time, fraction, and malformed numeric syntax intact."""
    from hyperion.text_norm import TextNormalizerFactory

    expressions = ("2024-03-08", "12:30", "1/2", "1e-", "1e3.4", "2×10^+")
    for language in TextNormalizerFactory.normalizers:
        if language == "eng":
            continue
        normalize = TextNormalizerFactory.create(language)
        for expression in expressions:
            assert normalize(expression) == expression, (language, expression)


@pytest.mark.parametrize(
    "normalizer, expression",
    [
        (FrenchDigitsToWordsNumberNormalizer, "01e3"),
        (CatalanDigitsToWordsNumberNormalizer, "1e1000000000000000001"),
    ],
)
def test_scientific_notation_outside_valid_mantissa_or_range_is_preserved(
    normalizer, expression
):
    assert normalizer()(expression) == expression
