"""Regression coverage for the common non-English text-normalizer interface."""

import inspect
import json

import pytest
from jsonargparse import ArgumentParser

from hyperion.text_norm import (
    MultilingualTextNormalizer,
    SpanishTextNormalizer,
    TextNormalizerFactory,
)


def test_spanish_shared_options_and_number_directions():
    reverse = SpanishTextNormalizer()
    forward = SpanishTextNormalizer(
        standardize_numbers_words_to_digits=True,
        standardize_numbers_digits_to_words=False,
    )
    disabled = SpanishTextNormalizer(
        standardize_numbers_words_to_digits=False,
        standardize_numbers_digits_to_words=False,
    )

    # The number layer is being updated concurrently. Use call-local test
    # doubles to exercise only the text layer's direction routing.
    class NumberStandIn:
        def __init__(self, replacement):
            self.replacement = replacement

        def __call__(self, text):
            return text.replace("12", self.replacement)

        @staticmethod
        def protect_unsupported_numbers(text):
            return text, {}

        @staticmethod
        def restore_protected_numbers(text, _protected):
            return text

        @staticmethod
        def qualify_locale_currency_symbols(text):
            return text

        @staticmethod
        def qualify_pab_currency_symbol(text):
            return text

        @staticmethod
        def qualify_crc_currency_symbol(text):
            return text

        @staticmethod
        def normalize_ordinal_abbreviations(text):
            return text

    reverse.number_normalizer._normalizer = NumberStandIn("doce")
    assert reverse("doce 12") == "doce doce"
    assert reverse.standardize_numbers_words_to_digits is False
    forward.forward_number_normalizer = lambda text: text.replace("doce", "12")
    assert forward("doce 12") == "12 12"
    assert disabled("doce 12") == "doce 12"
    with pytest.raises(ValueError, match="mutually exclusive"):
        SpanishTextNormalizer(
            standardize_numbers_words_to_digits=True,
            standardize_numbers_digits_to_words=True,
        )


def test_shared_text_policies_are_applied_and_preserve_protected_content():
    normalizer = SpanishTextNormalizer(
        standardize_numbers_words_to_digits=False,
        standardize_numbers_digits_to_words=False,
        remove_punctuation=False,
        remove_symbols=False,
        protect_urls=True,
        protected_literals=["<|speaker_id_0|>"],
        whitespace_policy="preserve_lines",
    )
    text = "Hola\nhttps://example.com/a?x=1 <|speaker_id_0|>"
    assert normalizer(text) == text.lower()

    preserve_markup = SpanishTextNormalizer(markup_policy="preserve")
    markup = '<speak time="1s">hola</speak>'
    assert preserve_markup(markup) == markup
    reject_markup = SpanishTextNormalizer(markup_policy="reject")
    with pytest.raises(ValueError, match="markup_policy"):
        reject_markup(markup)


def test_constructor_configuration_and_diagnostics_round_trip():
    mapping = {"[noise]": ""}
    normalizer = SpanishTextNormalizer(
        annotation_replacements=mapping,
        standardize_numbers_digits_to_words=False,
    )
    mapping["[noise]"] = "changed"
    config = json.loads(json.dumps(normalizer.get_config(), ensure_ascii=False))
    restored = type(normalizer)(**config)
    assert restored("hola [noise] 12") == normalizer("hola [noise] 12")
    result = normalizer.normalize_with_diagnostics("hola [noise]")
    assert result.text == normalizer("hola [noise]")
    assert any(event.stage == "annotation_replacements" for event in result.events)

    normalizer.number_normalizer._normalizer.rule_overrides = {"custom": "value"}
    with pytest.raises(ValueError, match="number normalizer or its rules"):
        normalizer.get_config()


def test_basic_normalizer_exports_its_extended_shared_options():
    from hyperion.text_norm import BasicTextNormalizer

    normalizer = BasicTextNormalizer(
        markup_policy="preserve",
        protect_urls=True,
        whitespace_policy="preserve_lines",
    )
    restored = BasicTextNormalizer(**normalizer.get_config())
    markup = '<speak time="1s">a\nb</speak>'
    assert restored(markup) == normalizer(markup) == markup


def test_common_signature_and_task_argument_helpers_are_exposed():
    from hyperion.text_norm.text_normalizer import BasicTextNormalizer

    signature = inspect.signature(SpanishTextNormalizer)
    common_options = set(inspect.signature(BasicTextNormalizer).parameters)
    assert "standardize_numbers_words_to_digits" in common_options
    assert "standardize_numbers_digits_to_words" in common_options
    assert "standardize_numbers" not in common_options
    assert "standardize_numbers_rev" not in common_options
    for name in common_options:
        assert name in signature.parameters

    for register in (
        SpanishTextNormalizer.add_wer_class_args,
        SpanishTextNormalizer.add_asr_class_args,
        SpanishTextNormalizer.add_tts_class_args,
    ):
        parser = ArgumentParser()
        register(parser, prefix="text_norm")
        args = parser.parse_args(["--text_norm.whitespace-policy", "preserve_lines"])
        assert args.text_norm.whitespace_policy == "preserve_lines"


@pytest.mark.parametrize("task", ["wer", "asr", "tts"])
def test_non_english_task_defaults_match_english_common_policy(task):
    from hyperion.text_norm import EnglishTextNormalizer

    english_parser = ArgumentParser()
    getattr(EnglishTextNormalizer, f"add_{task}_class_args")(english_parser)
    english_defaults = english_parser.parse_args([]).as_dict()

    spanish_parser = ArgumentParser()
    getattr(SpanishTextNormalizer, f"add_{task}_class_args")(spanish_parser)
    spanish_defaults = spanish_parser.parse_args([]).as_dict()

    common_options = set(inspect.signature(SpanishTextNormalizer).parameters)
    common_options.discard("remove_fillers")  # Filler policy stays language-specific.
    assert {
        name: spanish_defaults[name]
        for name in common_options
        if name in english_defaults
    } == {
        name: english_defaults[name]
        for name in common_options
        if name in english_defaults
    }


def test_ukrainian_modifier_apostrophe_is_preserved():
    from hyperion.text_norm import UkrainianTextNormalizer

    normalizer = UkrainianTextNormalizer(
        standardize_numbers_words_to_digits=False,
        standardize_numbers_digits_to_words=False,
    )
    assert normalizer("пʼять") == "пʼять"


def test_factory_and_multilingual_propagate_common_options():
    factory_normalizer = TextNormalizerFactory.create(
        "spa",
        standardize_numbers_words_to_digits=True,
        standardize_numbers_digits_to_words=False,
        whitespace_policy="preserve_lines",
    )
    factory_normalizer.forward_number_normalizer = lambda text: text.replace(
        "doce", "12"
    )
    assert factory_normalizer("doce") == "12"
    assert factory_normalizer("a\nb") == "a\nb"

    multilingual = MultilingualTextNormalizer(
        standardize_numbers_words_to_digits=False,
        standardize_numbers_digits_to_words=False,
        whitespace_policy="preserve_lines",
    )
    assert multilingual("a\nb", "spa") == "a\nb"
    config = json.loads(json.dumps(multilingual.get_config(), ensure_ascii=False))
    restored = MultilingualTextNormalizer(**config)
    assert restored("a\nb", "spa") == "a\nb"

    with pytest.raises(ValueError, match="cannot override shared options"):
        MultilingualTextNormalizer(normalizer_options={"spa": {"lowercase": False}})

    multilingual("hello", "spa")
    cached = multilingual._get_normalizer("spa", None, None)
    cached.lowercase = False
    with pytest.raises(ValueError, match="customized independently"):
        multilingual.get_config()


def test_text_normalizer_factory_cli_uses_directional_number_options():
    parser = ArgumentParser()
    TextNormalizerFactory.add_class_args(parser)
    args = parser.parse_args(
        [
            "--language",
            "spa",
            "--standardize-numbers-words-to-digits",
            "--no_standardize-numbers-digits-to-words",
        ]
    )
    assert args.standardize_numbers_words_to_digits is True
    assert args.standardize_numbers_digits_to_words is False
    normalizer = TextNormalizerFactory.create(
        args.language,
        standardize_numbers_words_to_digits=args.standardize_numbers_words_to_digits,
        standardize_numbers_digits_to_words=args.standardize_numbers_digits_to_words,
    )
    assert normalizer.standardize_numbers_words_to_digits is True


def test_number_policies_are_forwarded_only_to_their_direction():
    class ForwardProbe:
        def __init__(self, currency_ambiguity_policy="legacy", dialect=None):
            self.currency_ambiguity_policy = currency_ambiguity_policy
            self.dialect = dialect

    class ReverseProbe:
        def __init__(
            self,
            dialect=None,
            measurement_mode="preserve",
            range_mode="preserve",
            date_order=None,
            time_mode="preserve",
            fraction_mode="preserve",
            year_mode="preserve",
            digit_sequence_mode="cardinal",
            lowercase_generated_units=True,
        ):
            self.dialect = dialect
            self.measurement_mode = measurement_mode
            self.range_mode = range_mode
            self.date_order = date_order
            self.time_mode = time_mode
            self.fraction_mode = fraction_mode
            self.year_mode = year_mode
            self.digit_sequence_mode = digit_sequence_mode
            self.lowercase_generated_units = lowercase_generated_units

    forward = SpanishTextNormalizer(
        standardize_numbers_words_to_digits=False,
        standardize_numbers_digits_to_words=False,
        currency_ambiguity_policy="conservative",
    )
    forward.forward_number_normalizer = ForwardProbe()
    forward.number_normalizer = ReverseProbe()
    forward.standardize_numbers_words_to_digits = True
    forward._configure_number_directions()
    assert (
        forward.forward_number_normalizer._normalizer.currency_ambiguity_policy
        == "conservative"
    )
    assert not forward.number_normalizer._enabled

    reverse = SpanishTextNormalizer(
        standardize_numbers_words_to_digits=False,
        standardize_numbers_digits_to_words=False,
        measurement_mode="verbalize",
        lowercase=False,
        lowercase_generated_units=True,
    )
    reverse.forward_number_normalizer = ForwardProbe()
    reverse.number_normalizer = ReverseProbe()
    reverse.standardize_numbers_digits_to_words = True
    reverse._configure_number_directions()
    configured = reverse.number_normalizer._normalizer
    assert configured.measurement_mode == "verbalize"
    assert configured.lowercase_generated_units is False
    assert not reverse.forward_number_normalizer._enabled


def test_number_word_canonicalization_uses_the_forward_number_api():
    class CanonicalizerProbe:
        def __init__(self):
            self.calls = 0

        def canonicalize_number_words(self, text):
            self.calls += 1
            return text.replace("doce", "12")

        @staticmethod
        def protect_unsupported_numbers(text):
            return text, {}

        @staticmethod
        def restore_protected_numbers(text, _protected):
            return text

    normalizer = SpanishTextNormalizer(
        standardize_numbers_words_to_digits=False,
        standardize_numbers_digits_to_words=False,
        canonicalize_number_words=True,
    )
    probe = CanonicalizerProbe()
    normalizer.forward_number_normalizer._normalizer = probe

    assert normalizer("doce") == "12"
    assert probe.calls == 1


def test_common_options_are_exposed_by_every_registered_normalizer():
    from hyperion.text_norm import BasicTextNormalizer

    common_options = set(inspect.signature(BasicTextNormalizer).parameters)
    for normalizer_class in set(TextNormalizerFactory.normalizers.values()):
        signature = inspect.signature(normalizer_class)
        assert common_options <= set(signature.parameters)
        assert callable(normalizer_class.add_wer_class_args)
        assert callable(normalizer_class.add_asr_class_args)
        assert callable(normalizer_class.add_tts_class_args)


def test_every_registered_normalizer_round_trips_shared_configuration():
    for normalizer_class in set(TextNormalizerFactory.normalizers.values()):
        normalizer = normalizer_class(
            standardize_numbers_words_to_digits=False,
            standardize_numbers_digits_to_words=False,
            annotation_replacements={"[noise]": ""},
            whitespace_policy="preserve_lines",
        )
        config = json.loads(json.dumps(normalizer.get_config(), ensure_ascii=False))
        restored = type(normalizer)(**config)
        text = "A [noise] (aside)\nB"
        assert restored(text) == normalizer(text)
        assert restored.normalize_with_diagnostics(text).text == normalizer(text)


def test_every_registered_normalizer_applies_shared_text_options():
    options = {
        "standardize_numbers_words_to_digits": False,
        "standardize_numbers_digits_to_words": False,
        "remove_punctuation": False,
        "remove_symbols": False,
        "lowercase": False,
        "normalize_apostrophes": False,
        "remove_bracketed_content": False,
        "remove_parenthesized_content": False,
        "whitespace_policy": "preserve_lines",
    }
    for normalizer_class in set(TextNormalizerFactory.normalizers.values()):
        normalizer = normalizer_class(**options)
        result = normalizer("A [x] (y)\nL’été!")
        assert all(value in result for value in ("A", "[x]", "(y)", "\n", "’", "!")), (
            normalizer_class.__name__,
            result,
        )

    preserved = SpanishTextNormalizer(
        standardize_numbers_words_to_digits=False,
        standardize_numbers_digits_to_words=False,
        preserve_punctuation="!",
        preserve_symbols="€",
    )
    result = preserved("Hola! €?")
    assert "!" in result
    assert "€" in result
    assert "?" not in result


def test_task_helpers_are_registered_for_every_language_class():
    for normalizer_class in set(TextNormalizerFactory.normalizers.values()):
        for task in ("wer", "asr", "tts"):
            parser = ArgumentParser()
            getattr(normalizer_class, f"add_{task}_class_args")(
                parser, prefix="normalizer"
            )
            parser.parse_args([])


def test_task_arguments_include_language_specific_settings():
    from hyperion.text_norm import ArabicTextNormalizer, UzbekTextNormalizer

    parser = ArgumentParser()
    ArabicTextNormalizer.add_wer_class_args(parser, prefix="text")
    args = parser.parse_args(["--text.dialect", "msa"])
    assert args.text.dialect == "msa"

    parser = ArgumentParser()
    UzbekTextNormalizer.add_asr_class_args(parser, prefix="text")
    args = parser.parse_args(["--text.script", "cyrillic"])
    assert args.text.script == "cyrillic"
