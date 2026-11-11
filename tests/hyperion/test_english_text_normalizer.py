"""Regression coverage for the English text normalization pipeline."""

import pytest

from hyperion.text_norm import BasicTextNormalizer, EnglishTextNormalizer
from hyperion.text_norm.english_number_normalizers import (
    EnglishDigitsToWordsNumberNormalizer,
    EnglishWordToDigitsNumberNormalizer,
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
        standardize_numbers_words_to_digits=True,
        standardize_numbers_digits_to_words=False,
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
        standardize_numbers_words_to_digits=True,
        standardize_numbers_digits_to_words=False,
        remove_punctuation=remove_punctuation,
        remove_symbols=remove_symbols,
    )
    assert normalize("twelve dollars! ∑") == expected


def test_english_selective_allowlists_preserve_only_configured_characters():
    normalize = EnglishTextNormalizer(
        standardize_numbers_digits_to_words=False,
        expand_contractions=False,
        preserve_punctuation="'-!?",
        preserve_symbols="€",
    )
    assert normalize("can't-stop, really! × €") == "can't-stop really! €"


def test_allowlisted_apostrophe_does_not_prevent_english_contraction_expansion():
    normalize = EnglishTextNormalizer(
        preserve_punctuation="'",
        standardize_numbers_digits_to_words=False,
    )
    assert normalize("can't") == "can not"


def test_english_numeric_protection_is_independent_of_character_allowlists():
    normalize = EnglishTextNormalizer(
        standardize_numbers_words_to_digits=True,
        standardize_numbers_digits_to_words=False,
    )
    assert normalize("twelve dollars! 50%.") == "$12 50%"


def test_verbalization_handles_attached_punctuation_and_unicode_annotations():
    assert EnglishTextNormalizer()("［noise］ Pay ＄１２, then ５０％!") == (
        "pay twelve dollars then fifty percent"
    )
    assert (
        EnglishTextNormalizer(remove_punctuation=False)("Pay $12, then 50%!")
        == "pay twelve dollars, then fifty percent!"
    )


def test_numeric_syntax_survives_without_number_conversion():
    normalize = EnglishTextNormalizer(standardize_numbers_digits_to_words=False)
    assert normalize("Price: $12.50; 50%.") == "price $12.50 50%"


def test_diacritics_are_removed_after_number_recognition():
    normalize = EnglishTextNormalizer(
        standardize_numbers_words_to_digits=True,
        standardize_numbers_digits_to_words=False,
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
    assert (
        EnglishWordToDigitsNumberNormalizer()("twelve dollars, three point five!")
        == "$12, 3.5!"
    )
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


def test_english_replacement_categories_are_independent():
    from hyperion.text_norm import EnglishTextNormalizer

    text = "can't Dr. gonna okay wi-fi everyday umm"
    baseline = EnglishTextNormalizer(remove_fillers=False, remove_punctuation=False)
    assert baseline(text) == "can not doctor . going to ok wifi every day hmm"

    contractions_off = EnglishTextNormalizer(
        expand_contractions=False,
        remove_fillers=False,
        remove_punctuation=False,
    )
    assert contractions_off(text) == "can't doctor . going to ok wifi every day hmm"

    abbreviations_off = EnglishTextNormalizer(
        expand_abbreviations=False,
        remove_fillers=False,
        remove_punctuation=False,
    )
    assert abbreviations_off("Dr. Smith") == "dr. smith"
    assert abbreviations_off("can't") == "can not"

    colloquialisms_off = EnglishTextNormalizer(
        normalize_colloquialisms=False,
        remove_fillers=False,
    )
    assert colloquialisms_off("gonna wanna everyday") == "gonna wanna every day"

    word_forms_off = EnglishTextNormalizer(
        canonicalize_word_forms=False,
        remove_fillers=False,
        remove_punctuation=False,
    )
    assert word_forms_off("okay wi-fi everyday gonna") == "okay wi-fi everyday going to"

    filler_spellings_off = EnglishTextNormalizer(
        normalize_filler_spellings=False,
        remove_fillers=False,
    )
    assert filler_spellings_off("umm hmm") == "umm hmm"
    assert filler_spellings_off("okay") == "ok"


@pytest.mark.parametrize(
    "policy, text, expected",
    [
        ("expand_contractions", "can't", "can not"),
        ("expand_abbreviations", "Dr.", "doctor ."),
        ("normalize_colloquialisms", "gonna", "going to"),
        ("canonicalize_word_forms", "okay", "ok"),
        ("normalize_filler_spellings", "umm", "hmm"),
    ],
)
def test_each_english_replacement_policy_can_be_enabled_alone(policy, text, expected):
    options = {
        "expand_contractions": False,
        "expand_abbreviations": False,
        "normalize_colloquialisms": False,
        "canonicalize_word_forms": False,
        "normalize_filler_spellings": False,
        "remove_fillers": False,
        "remove_punctuation": False,
    }
    options[policy] = True
    assert EnglishTextNormalizer(**options)(text) == expected


def test_english_replacer_master_switch_overrides_all_categories():
    normalize = EnglishTextNormalizer(
        use_replacers=False,
        expand_contractions=True,
        expand_abbreviations=True,
        normalize_colloquialisms=True,
        canonicalize_word_forms=True,
        normalize_filler_spellings=True,
        remove_fillers=False,
        remove_punctuation=False,
    )
    assert (
        normalize("can't Dr. gonna okay wi-fi umm") == "can't dr. gonna okay wi-fi umm"
    )


@pytest.mark.parametrize(
    "normalize_filler_spellings, remove_fillers, text, expected",
    [
        (True, False, "umm", "hmm"),
        (True, True, "umm", ""),
        (False, True, "umm", "umm"),
        (False, True, "uh", ""),
    ],
)
def test_filler_spelling_normalization_is_independent_of_filler_removal(
    normalize_filler_spellings, remove_fillers, text, expected
):
    normalize = EnglishTextNormalizer(
        normalize_filler_spellings=normalize_filler_spellings,
        remove_fillers=remove_fillers,
    )
    assert normalize(text) == expected


def test_replacement_categories_preserve_boundaries_and_order_when_disabled():
    normalize = EnglishTextNormalizer(
        expand_abbreviations=False,
        remove_fillers=False,
        remove_punctuation=False,
    )
    assert normalize("drake setup everydayness") == "drake set up everydayness"
    assert normalize("gonna wi-fi") == "going to wifi"


def test_replacement_options_propagate_through_factory_cli_and_multilingual():
    from jsonargparse import ArgumentParser

    from hyperion.text_norm import MultilingualTextNormalizer, TextNormalizerFactory

    factory_normalizer = TextNormalizerFactory.create(
        "eng",
        expand_contractions=False,
        normalize_colloquialisms=False,
        remove_punctuation=False,
    )
    assert factory_normalizer("can't gonna") == "can't gonna"
    assert factory_normalizer("okay") == "ok"

    multilingual = MultilingualTextNormalizer(
        expand_abbreviations=False,
        canonicalize_word_forms=False,
    )
    assert multilingual("Dr. okay can't", "eng") == "dr okay can not"
    assert multilingual("Bonjour!", "fra") == "bonjour"

    parser = ArgumentParser()
    TextNormalizerFactory.add_class_args(parser)
    args = parser.parse_args(
        [
            "--language",
            "eng",
            "--no_expand-contractions",
            "--no_expand-abbreviations",
            "--no_normalize-colloquialisms",
            "--no_canonicalize-word-forms",
            "--no_normalize-filler-spellings",
            "--no_remove-fillers",
            "--no_remove-punctuation",
        ]
    )
    cli_normalizer = TextNormalizerFactory.create(**args.as_dict())
    assert cli_normalizer("can't Dr. gonna okay umm") == "can't dr. gonna okay umm"


def test_english_spelling_normalization_is_optional_and_defaults_on():
    default = EnglishTextNormalizer(
        remove_fillers=False,
        remove_punctuation=False,
        standardize_numbers_digits_to_words=False,
    )
    enabled = EnglishTextNormalizer(
        normalize_spellings=True,
        remove_fillers=False,
        remove_punctuation=False,
        standardize_numbers_digits_to_words=False,
    )
    disabled = EnglishTextNormalizer(
        normalize_spellings=False,
        remove_fillers=False,
        remove_punctuation=False,
        standardize_numbers_digits_to_words=False,
    )

    assert default.normalize_spellings is True
    assert default("colour") == enabled("colour") == "color"
    assert disabled("colour") == "colour"
    assert default("colourx teh") == "colourx teh"
    assert default("colour!") == "color!"
    assert disabled("colour!") == "colour!"


@pytest.mark.parametrize(
    "use_replacers, normalize_spellings, expected",
    [
        (False, False, "colour okay"),
        (False, True, "color okay"),
        (True, False, "colour ok"),
        (True, True, "color ok"),
    ],
)
def test_spelling_normalization_is_independent_of_english_replacers(
    use_replacers, normalize_spellings, expected
):
    normalize = EnglishTextNormalizer(
        use_replacers=use_replacers,
        normalize_spellings=normalize_spellings,
        remove_fillers=False,
        standardize_numbers_digits_to_words=False,
    )
    assert normalize("colour okay") == expected


def test_spelling_normalization_is_independent_of_word_form_policy():
    spelling_only = EnglishTextNormalizer(
        canonicalize_word_forms=False,
        normalize_spellings=True,
        remove_fillers=False,
        standardize_numbers_digits_to_words=False,
    )
    word_forms_only = EnglishTextNormalizer(
        canonicalize_word_forms=True,
        normalize_spellings=False,
        remove_fillers=False,
        standardize_numbers_digits_to_words=False,
    )
    assert spelling_only("colour okay") == "color okay"
    assert word_forms_only("colour okay") == "colour ok"


def test_disabling_spelling_keeps_case_and_punctuation_options_independent():
    preserve_case = EnglishTextNormalizer(
        normalize_spellings=False,
        lowercase=False,
        remove_punctuation=False,
        remove_fillers=False,
        standardize_numbers_digits_to_words=False,
    )
    lowercase_text = EnglishTextNormalizer(
        normalize_spellings=False,
        lowercase=True,
        remove_punctuation=False,
        remove_fillers=False,
        standardize_numbers_digits_to_words=False,
    )
    assert preserve_case("COLOUR!") == "COLOUR!"
    assert lowercase_text("COLOUR!") == "colour!"


def test_spelling_option_propagates_through_factory_multilingual_cache_and_cli():
    from jsonargparse import ArgumentParser

    from hyperion.text_norm import MultilingualTextNormalizer, TextNormalizerFactory

    factory_normalizer = TextNormalizerFactory.create(
        "eng", normalize_spellings=False, standardize_numbers_digits_to_words=False
    )
    assert factory_normalizer("colour") == "colour"
    assert factory_normalizer.normalize_spellings is False

    multilingual = MultilingualTextNormalizer(
        normalize_spellings=False,
        max_normalizers=1,
    )
    assert multilingual("colour", "eng") == "colour"
    first_english = multilingual.normalizers[("eng", None, None)]
    assert first_english.normalize_spellings is False
    assert multilingual("color", "eng") == "color"
    assert multilingual.normalizers[("eng", None, None)] is first_english
    assert multilingual("Bonjour!", "fra") == "bonjour"
    assert ("eng", None, None) not in multilingual.normalizers
    assert multilingual("colour", "eng") == "colour"
    second_english = multilingual.normalizers[("eng", None, None)]
    assert second_english is not first_english
    assert second_english.normalize_spellings is False

    parser = ArgumentParser()
    TextNormalizerFactory.add_class_args(parser)
    default_args = parser.parse_args(["--language", "eng"])
    assert TextNormalizerFactory.create(**default_args.as_dict()).normalize_spellings
    enabled_args = parser.parse_args(["--language", "eng", "--normalize-spellings"])
    assert TextNormalizerFactory.create(**enabled_args.as_dict()).normalize_spellings
    disabled_args = parser.parse_args(["--language", "eng", "--no_normalize-spellings"])
    assert not TextNormalizerFactory.create(
        **disabled_args.as_dict()
    ).normalize_spellings


def test_conservative_contraction_mode_expands_only_supported_forms():
    normalize = EnglishTextNormalizer(
        contraction_expansion_mode="conservative",
        abbreviation_expansion_mode="conservative",
        remove_punctuation=False,
        remove_fillers=False,
        normalize_spellings=False,
        standardize_numbers_digits_to_words=False,
    )
    assert normalize("can't won't shan't I'm we're they've he'll let's y'all") == (
        "can not will not shall not i am we are they have he will let us you all"
    )
    assert normalize("he's been she'd been he'd gone they'd done") == (
        "he has been she had been he had gone they had done"
    )


def test_legacy_expansion_modes_match_the_existing_default_behavior():
    defaults = EnglishTextNormalizer(remove_punctuation=False)
    explicit_legacy = EnglishTextNormalizer(
        contraction_expansion_mode="legacy",
        abbreviation_expansion_mode="legacy",
        remove_punctuation=False,
    )
    text = "he's ready she'd leave ain't han't ma'am Dr. Smith St. John"
    assert explicit_legacy(text) == defaults(text)
    assert explicit_legacy(text) == (
        "he is ready she would leave aint has not madam doctor . smith saint . john"
    )


def test_conservative_contraction_mode_preserves_ambiguous_forms():
    normalize = EnglishTextNormalizer(
        contraction_expansion_mode="conservative",
        remove_punctuation=False,
        remove_fillers=False,
        normalize_spellings=False,
        standardize_numbers_digits_to_words=False,
    )
    text = "he's ready he's gone John's book the company's policy that's it"
    text += " he'd leave I'd better go ain't han't ma'am"
    assert normalize(text) == (
        "he's ready he's gone john's book the company's policy that's it "
        "he'd leave i'd better go ain't han't ma'am"
    )


def test_conservative_contractions_require_recognized_stems_and_preserve_quotes():
    normalize = EnglishTextNormalizer(
        contraction_expansion_mode="conservative",
        remove_punctuation=False,
        remove_fillers=False,
        normalize_spellings=False,
        standardize_numbers_digits_to_words=False,
    )
    assert normalize(
        "we're ready don't go John're here company' ve failed "
        "he's gone she's got John's book"
    ) == (
        "we are ready do not go john're here company' ve failed "
        "he's gone she's got john's book"
    )
    assert normalize("say 'hello' and a quoted 's") == "say 'hello' and a quoted 's"
    assert normalize("I 'm ready; we ' re here; do n't move") == (
        "i am ready; we are here; do not move"
    )


def test_conservative_expansion_handles_case_when_lowercasing_is_disabled():
    normalize = EnglishTextNormalizer(
        contraction_expansion_mode="conservative",
        abbreviation_expansion_mode="conservative",
        lowercase=False,
        remove_punctuation=False,
        remove_fillers=False,
        normalize_spellings=False,
        standardize_numbers_digits_to_words=False,
    )
    assert normalize("I'm ready, Mr. Smith; John's book") == (
        "I am ready, mister Smith; John's book"
    )


def test_conservative_expansion_respects_apostrophe_normalization_option():
    normalize = EnglishTextNormalizer(
        contraction_expansion_mode="conservative",
        normalize_apostrophes=False,
        remove_punctuation=False,
        remove_fillers=False,
        normalize_spellings=False,
        standardize_numbers_digits_to_words=False,
    )
    assert normalize("I'm ready") == "i am ready"
    assert normalize("I’m ready") == "i’m ready"


def test_conservative_abbreviation_mode_only_expands_dotted_honorifics():
    normalize = EnglishTextNormalizer(
        abbreviation_expansion_mode="conservative",
        remove_punctuation=False,
        remove_parenthesized_content=False,
        remove_fillers=False,
        normalize_spellings=False,
        standardize_numbers_digits_to_words=False,
    )
    assert normalize(
        "Mr. Smith mrs. Jones St. John Main St. Dr. Smith Oak Dr. West "
        "drake street general representative assoc mr_robot US U.S. "
        "https://example.test/Mr.Smith report.Mr.Smith Mr.file (Mr. Smith),"
    ) == (
        "mister smith missus jones st. john main st. dr. smith oak dr. west "
        "drake street general representative assoc mr_robot us u.s. "
        "https://example.test/mr.smith report.mr.smith mr.file (mister smith),"
    )
    assert normalize("Mr.") == "mr."


def test_expansion_modes_are_independent_and_category_switches_take_precedence():
    mixed_modes = EnglishTextNormalizer(
        contraction_expansion_mode="legacy",
        abbreviation_expansion_mode="conservative",
        remove_punctuation=False,
        remove_fillers=False,
        standardize_numbers_digits_to_words=False,
    )
    assert mixed_modes("he's ready Mr. Smith Dr. Smith") == (
        "he is ready mister smith dr. smith"
    )

    contractions_disabled = EnglishTextNormalizer(
        contraction_expansion_mode="conservative",
        abbreviation_expansion_mode="conservative",
        expand_contractions=False,
        remove_punctuation=False,
        remove_fillers=False,
        standardize_numbers_digits_to_words=False,
    )
    assert contractions_disabled("I 'm Mr. Smith") == "i'm mister smith"

    abbreviations_disabled = EnglishTextNormalizer(
        contraction_expansion_mode="conservative",
        abbreviation_expansion_mode="conservative",
        expand_abbreviations=False,
        remove_punctuation=False,
        remove_fillers=False,
        standardize_numbers_digits_to_words=False,
    )
    assert abbreviations_disabled("can't Mr. Smith") == "can not mr. smith"

    all_disabled = EnglishTextNormalizer(
        use_replacers=False,
        contraction_expansion_mode="conservative",
        abbreviation_expansion_mode="conservative",
        remove_punctuation=False,
        remove_fillers=False,
        standardize_numbers_digits_to_words=False,
    )
    assert all_disabled("I 'm Mr. Smith") == "i'm mr. smith"

    other_policies_remain_active = EnglishTextNormalizer(
        contraction_expansion_mode="conservative",
        abbreviation_expansion_mode="conservative",
        normalize_spellings=True,
        remove_fillers=False,
        standardize_numbers_digits_to_words=False,
    )
    assert other_policies_remain_active("colour okay") == "color ok"


@pytest.mark.parametrize(
    "kwargs, message",
    [
        (
            {"contraction_expansion_mode": "guess"},
            "contraction_expansion_mode must be 'legacy' or 'conservative'",
        ),
        (
            {"abbreviation_expansion_mode": "guess"},
            "abbreviation_expansion_mode must be 'legacy' or 'conservative'",
        ),
    ],
)
def test_expansion_modes_reject_unknown_values(kwargs, message):
    with pytest.raises(ValueError, match=message):
        EnglishTextNormalizer(**kwargs)


def test_expansion_modes_propagate_through_factory_multilingual_cache_and_cli():
    from jsonargparse import ArgumentParser

    from hyperion.text_norm import MultilingualTextNormalizer, TextNormalizerFactory

    factory_normalizer = TextNormalizerFactory.create(
        "eng",
        contraction_expansion_mode="conservative",
        abbreviation_expansion_mode="conservative",
        remove_punctuation=False,
        standardize_numbers_digits_to_words=False,
    )
    assert factory_normalizer("he's gone Mr. Smith") == "he's gone mister smith"
    assert factory_normalizer.contraction_expansion_mode == "conservative"
    assert factory_normalizer.abbreviation_expansion_mode == "conservative"

    multilingual = MultilingualTextNormalizer(
        contraction_expansion_mode="conservative",
        abbreviation_expansion_mode="conservative",
        max_normalizers=1,
        remove_punctuation=False,
    )
    assert multilingual("he's gone Mr. Smith", "eng") == "he's gone mister smith"
    first_english = multilingual.normalizers[("eng", None, None)]
    assert multilingual("he's ready", "eng") == "he's ready"
    assert multilingual.normalizers[("eng", None, None)] is first_english
    assert multilingual("Bonjour!", "fra") == "bonjour!"
    assert ("eng", None, None) not in multilingual.normalizers
    assert multilingual("he's gone Mr. Smith", "eng") == "he's gone mister smith"
    recreated_english = multilingual.normalizers[("eng", None, None)]
    assert recreated_english is not first_english
    assert recreated_english.contraction_expansion_mode == "conservative"
    assert recreated_english.abbreviation_expansion_mode == "conservative"

    parser = ArgumentParser()
    TextNormalizerFactory.add_class_args(parser)
    defaults = parser.parse_args(["--language", "eng"])
    default_normalizer = TextNormalizerFactory.create(**defaults.as_dict())
    assert default_normalizer.contraction_expansion_mode == "legacy"
    assert default_normalizer.abbreviation_expansion_mode == "legacy"

    selected = parser.parse_args(
        [
            "--language",
            "eng",
            "--contraction-expansion-mode",
            "conservative",
            "--abbreviation-expansion-mode",
            "conservative",
        ]
    )
    selected_normalizer = TextNormalizerFactory.create(**selected.as_dict())
    assert selected_normalizer.contraction_expansion_mode == "conservative"
    assert selected_normalizer.abbreviation_expansion_mode == "conservative"

    with pytest.raises(SystemExit):
        parser.parse_args(
            ["--language", "eng", "--contraction-expansion-mode", "guess"]
        )
