"""Regression coverage for the English text normalization pipeline."""

import pytest

from hyperion.text_norm import BasicTextNormalizer, EnglishTextNormalizer
from hyperion.text_norm.english_number_normalizers import (
    EnglishWordToDigitsNumberNormalizer,
    EnglishDigitsToWordsNumberNormalizer,
)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("ＴＷＥＬＶＥ ＤＯＬＬＡＲＳ．", "$12"),
        ("I owe twelve dollars.", "i owe $12"),
        ("Three point five!", "3.5"),
        ("Fifty percent.", "50%"),
        ("Minus twelve.", "-12"),
        ("twelve dollars, twenty percent.", "$12 20%"),
        ("$1,000, please.", "$1000 please"),
    ],
)
def test_digit_output_survives_character_cleanup(text, expected):
    normalize = EnglishTextNormalizer(
        standardize_numbers=True, standardize_numbers_rev=False
    )
    assert normalize(text) == expected


@pytest.mark.parametrize(
    "remove_punctuation, remove_symbols, expected",
    [
        (True, True, "$12"),
        (False, True, "$12!"),
        (True, False, "$12 ∑"),
        (False, False, "$12! ∑"),
    ],
)
def test_character_options_apply_outside_numeric_output(
    remove_punctuation, remove_symbols, expected
):
    normalize = EnglishTextNormalizer(
        standardize_numbers=True,
        standardize_numbers_rev=False,
        remove_punctuation=remove_punctuation,
        remove_symbols=remove_symbols,
    )
    assert normalize("twelve dollars! ∑") == expected


def test_verbalization_handles_attached_punctuation_and_unicode_annotations():
    assert EnglishTextNormalizer()("［noise］ Pay ＄１２, then ５０％!") == (
        "pay twelve dollars then fifty percent"
    )
    assert (
        EnglishTextNormalizer(remove_punctuation=False)("Pay $12, then 50%!")
        == "pay twelve dollars, then fifty percent!"
    )


def test_numeric_syntax_survives_without_number_conversion():
    normalize = EnglishTextNormalizer(standardize_numbers_rev=False)
    assert normalize("Price: $12.50; 50%.") == "price $12.50 50%"


def test_diacritics_are_removed_after_number_recognition():
    normalize = EnglishTextNormalizer(
        standardize_numbers=True,
        standardize_numbers_rev=False,
        remove_diacritics=True,
        unicode_normalization="none",
    )
    # The accented spelling is not recognized as the English number word.
    assert normalize("twélve dollars.") == "twelve dollars"
    assert normalize("ＴＷＥＬＶＥ ＤＯＬＬＡＲＳ．") == "$12"


def test_character_splitting_happens_after_number_conversion():
    normalize = EnglishTextNormalizer(split_chars=True)
    assert normalize("１２!") == "t w e l v e"


def test_number_normalizers_preserve_punctuation_boundaries():
    assert EnglishWordToDigitsNumberNormalizer()("twelve dollars, three point five!") == "$12, 3.5!"
    assert EnglishDigitsToWordsNumberNormalizer()("$12, 50%!") == (
        "twelve dollars, fifty percent!"
    )


def test_basic_normalizer_still_combines_unicode_and_character_cleanup():
    normalize = BasicTextNormalizer(remove_diacritics=True)
    assert normalize("Ｃａｆé, $12!") == "cafe 12"


@pytest.mark.parametrize(
    "text, expected",
    [
        ("I 'm ready", "i am ready"),
        ("We ' re here", "we are here"),
        ("They ' ve finished", "they have finished"),
        ("He 'll go", "he will go"),
        ("He 'd been there", "he had been there"),
        ("It 's ready", "it is ready"),
        ("do n't move", "do not move"),
        ("did n ' t go", "did not go"),
        ("ca n't go", "can not go"),
        ("won 't go", "will not go"),
        ("shan 't go", "shall not go"),
        ("sha n't go", "shall not go"),
        ("Let ' s go", "let us go"),
        ("y 'all", "you all"),
        ("ma 'am", "madam"),
        ("Ｉ ＇ｍ ready", "i am ready"),
        ("I [noise] ’m ready", "i am ready"),
    ],
)
def test_targeted_contraction_spacing_runs_before_expansion(text, expected):
    assert EnglishTextNormalizer()(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "say 'hello'",
        "say 'hello' and 'goodbye'",
        "I 'm'",
        "we 're'",
        "John 's",
        "I\n'm",
        "I\r\n'm",
    ],
)
def test_contraction_spacing_preserves_quotes_unknown_stems_and_line_breaks(text):
    assert EnglishTextNormalizer._normalize_contraction_spacing(text) == text


def test_contraction_spacing_preserves_case_and_apostrophe_configuration():
    assert EnglishTextNormalizer._normalize_contraction_spacing("I 'M") == "I'M"
    assert EnglishTextNormalizer(lowercase=False)("I 'm ready") == "I am ready"
    assert (
        EnglishTextNormalizer(normalize_apostrophes=False, remove_punctuation=False)(
            "I ’m ready"
        )
        == "i ’m ready"
    )


def test_contraction_spacing_does_not_join_ordinary_quotations_in_pipeline():
    normalize = EnglishTextNormalizer(remove_punctuation=False)
    assert normalize("say 'hello' and 'goodbye'") == "say 'hello' and 'goodbye'"
    assert normalize("I 'm' and we 're'") == "i 'm' and we 're'"


def test_english_regex_replacers_can_be_disabled():
    text = "I 'm okay, gonna setup!"
    assert EnglishTextNormalizer(remove_punctuation=False)(text) == (
        "i am ok, going to set up!"
    )
    assert (
        EnglishTextNormalizer(use_replacers=False, remove_punctuation=False)(text)
        == "i'm okay, gonna setup!"
    )
    assert EnglishTextNormalizer(use_replacers=False)("I owe 12.") == "i owe twelve"


def test_factory_cli_can_disable_english_regex_replacers():
    from jsonargparse import ArgumentParser

    from hyperion.text_norm import TextNormalizerFactory

    parser = ArgumentParser()
    TextNormalizerFactory.add_class_args(parser)
    args = parser.parse_args(
        ["--language", "eng", "--no_use-replacers", "--no_remove-punctuation"]
    )
    normalize = TextNormalizerFactory.create(**args.as_dict())
    assert normalize("I'm okay") == "i'm okay"
    assert not normalize.use_replacers
    assert TextNormalizerFactory.create("fra", use_replacers=False)("Bonjour!") == (
        "bonjour"
    )


def test_multilingual_normalizer_passes_english_replacer_policy_to_cache():
    from hyperion.text_norm import MultilingualTextNormalizer

    normalize = MultilingualTextNormalizer(
        use_replacers=False, remove_punctuation=False
    )
    assert normalize("I'm okay", "eng") == "i'm okay"
    cached = normalize.normalizers[("eng", None, None)]
    assert not cached.use_replacers
    assert normalize("I'm okay", "en") == "i'm okay"
    assert normalize.normalizers[("eng", None, None)] is cached
    assert normalize("Bonjour!", "fra") == "bonjour!"


def test_base_filler_removal_is_optional_and_uses_whole_unicode_tokens():
    assert BasicTextNormalizer()("hmm uh ah eh um") == "hmm uh ah eh um"
    normalize = BasicTextNormalizer(remove_fillers=True, lowercase=False)
    assert callable(normalize.remove_fillers)
    assert normalize("Hmm, UH! ah eh um") == "ah eh um"
    assert normalize("hmming uhuru album") == "hmming uhuru album"
    assert normalize.remove_fillers("hmm\u0301") == "hmm\u0301"


def test_english_overrides_base_fillers_and_reuses_shared_method():
    assert EnglishTextNormalizer.remove_fillers is BasicTextNormalizer.remove_fillers
    assert EnglishTextNormalizer()("uh hmm ah eh hello") == "hello"
    assert EnglishTextNormalizer(remove_fillers=False)("uh hmm ah eh hello") == (
        "uh hmm ah eh hello"
    )
    assert BasicTextNormalizer(remove_fillers=True)("ah eh") == "ah eh"
    assert EnglishTextNormalizer(lowercase=False)("UH Hello") == "Hello"


def test_subclasses_can_override_literal_filler_tokens():
    class CustomNormalizer(BasicTextNormalizer):
        fillers = ("uh-huh", "a+b")

    normalize = CustomNormalizer(remove_fillers=True, remove_punctuation=False)
    assert normalize("uh-huh a+b axb hello") == "axb hello"
    normalize.fillers = ()
    assert normalize("uh-huh") == "uh-huh"


def test_filler_policy_propagates_through_factory_multilingual_and_cli():
    from jsonargparse import ArgumentParser

    from hyperion.text_norm import MultilingualTextNormalizer, TextNormalizerFactory

    assert TextNormalizerFactory.create("eng")("uh hello") == "hello"
    assert TextNormalizerFactory.create("fra")("uh bonjour") == "uh bonjour"
    assert TextNormalizerFactory.create("fra", remove_fillers=True)("uh bonjour") == (
        "bonjour"
    )
    normalize = MultilingualTextNormalizer(remove_fillers=False)
    assert normalize("uh hello", "eng") == "uh hello"
    assert normalize("uh bonjour", "fra") == "uh bonjour"

    parser = ArgumentParser()
    TextNormalizerFactory.add_class_args(parser)
    default = parser.parse_args(["--language", "eng"])
    assert TextNormalizerFactory.create(**default.as_dict())("uh hello") == "hello"
    disabled = parser.parse_args(["--language", "eng", "--no_remove-fillers"])
    assert TextNormalizerFactory.create(**disabled.as_dict())("uh hello") == "uh hello"
    enabled = parser.parse_args(["--language", "fra", "--remove-fillers"])
    assert TextNormalizerFactory.create(**enabled.as_dict())("uh bonjour") == "bonjour"
