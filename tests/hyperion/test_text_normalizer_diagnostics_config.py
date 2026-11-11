import json

import pytest

from hyperion.text_norm.english_text_normalizer import EnglishTextNormalizer
from hyperion.text_norm.multilingual_text_normalizer import MultilingualTextNormalizer
from hyperion.text_norm.spanish_text_normalizer import SpanishTextNormalizer
from hyperion.text_norm.text_normalizer import BasicTextNormalizer
from hyperion.text_norm.text_normalizer_factory import TextNormalizerFactory


def test_basic_config_round_trip_and_diagnostics():
    normalizer = BasicTextNormalizer(
        remove_punctuation=False,
        remove_symbols=False,
        remove_diacritics=True,
        split_chars=True,
        normalize_apostrophes=False,
        lowercase=False,
        remove_bracketed_content=False,
        remove_parenthesized_content=True,
        unicode_normalization="NFC",
        remove_fillers=True,
        preserve_punctuation="!",
        preserve_symbols="€",
        annotation_replacements={"[noise]": "noise"},
    )
    config = json.loads(json.dumps(normalizer.get_config(), ensure_ascii=False))
    assert {
        "remove_punctuation",
        "remove_symbols",
        "remove_diacritics",
        "split_chars",
        "normalize_apostrophes",
        "lowercase",
        "remove_bracketed_content",
        "remove_parenthesized_content",
        "unicode_normalization",
        "remove_fillers",
        "preserve_punctuation",
        "preserve_symbols",
        "annotation_replacements",
    } <= config.keys()
    restored = BasicTextNormalizer(**config)
    text = "Hi [noise] (aside) uh!"
    result = normalizer.normalize_with_diagnostics(text)

    assert result.text == normalizer(text) == restored(text)
    annotation = next(
        event for event in result.events if event.stage == "annotation_replacements"
    )
    assert annotation.category == "annotation_replacement_applied"
    assert annotation.input_span == (3, 10)
    assert (
        json.loads(json.dumps(result.to_dict(), ensure_ascii=False))["text"]
        == result.text
    )
    config["annotation_replacements"]["[noise]"] = "changed"
    assert normalizer.annotation_replacements["[noise]"] == "noise"
    assert BasicTextNormalizer().get_config()["annotation_replacements"] is None
    assert (
        BasicTextNormalizer(annotation_replacements={}).get_config()[
            "annotation_replacements"
        ]
        == {}
    )


def test_annotation_span_tracks_unicode_compatibility_expansion():
    normalizer = BasicTextNormalizer(annotation_replacements={"ffi": "token"})
    result = normalizer.normalize_with_diagnostics("ﬃ")

    assert result.text == "token"
    event = next(event for event in result.events if event.input_span is not None)
    assert event.original == "ﬃ"
    assert event.input_span == (0, 1)


def test_basic_diagnostics_report_removed_content_and_no_state_leaks():
    normalizer = BasicTextNormalizer(remove_fillers=True)
    first = normalizer.normalize_with_diagnostics("hello (aside) uh!")
    second = normalizer.normalize_with_diagnostics("hello")

    categories = {event.category for event in first.events}
    assert "removed_content" in categories
    assert first.text == normalizer("hello (aside) uh!")
    assert second.text == "hello"
    assert second.events == []
    assert all(event.input_span is None for event in first.events)

    empty = BasicTextNormalizer().normalize_with_diagnostics("!!!")
    assert empty.text == ""
    empty_events = [event for event in empty.events if event.category == "empty_output"]
    assert len(empty_events) == 1
    assert empty_events[0].original == "!!!"


def test_diagnostics_report_diacritic_removal():
    normalizer = BasicTextNormalizer(remove_diacritics=True)
    result = normalizer.normalize_with_diagnostics("café")

    assert result.text == "cafe"
    event = next(event for event in result.events if event.stage == "diacritic_removal")
    assert event.category == "removed_content"
    assert event.original == "\u0301"
    assert event.input_span is None


def test_enclosing_annotation_removal_does_not_report_surviving_mapping():
    normalizer = BasicTextNormalizer(
        annotation_replacements={"[noise]": "noise"},
        remove_bracketed_content=True,
    )
    result = normalizer.normalize_with_diagnostics("[[noise]]")

    assert result.text == ""
    assert not any(
        event.category == "annotation_replacement_applied" for event in result.events
    )
    removal = next(
        event for event in result.events if event.rule == "balanced_delimiters"
    )
    assert removal.original == "[[noise]]"


def test_english_config_round_trip_and_number_direction():
    normalizer = EnglishTextNormalizer(
        standardize_numbers_words_to_digits=True,
        standardize_numbers_digits_to_words=False,
        remove_fillers=False,
        use_replacers=False,
        normalize_spellings=False,
        contraction_expansion_mode="conservative",
        abbreviation_expansion_mode="conservative",
        annotation_replacements={"[noise]": ""},
    )
    config = json.loads(json.dumps(normalizer.get_config(), ensure_ascii=False))
    assert {
        "standardize_numbers_words_to_digits",
        "standardize_numbers_digits_to_words",
        "use_replacers",
        "expand_contractions",
        "expand_abbreviations",
        "normalize_colloquialisms",
        "canonicalize_word_forms",
        "normalize_filler_spellings",
        "normalize_spellings",
        "contraction_expansion_mode",
        "abbreviation_expansion_mode",
    } <= config.keys()
    restored = EnglishTextNormalizer(**config)
    for text in ("one hundred and five", "[noise]", "a £1.25 amount"):
        assert restored(text) == normalizer(text)
    assert config["standardize_numbers_words_to_digits"] is True
    assert config["standardize_numbers_digits_to_words"] is False

    factory_normalizer = TextNormalizerFactory.create(
        "eng", standardize_numbers_digits_to_words=False
    )
    assert (
        factory_normalizer.get_config()["standardize_numbers_digits_to_words"] is False
    )
    assert factory_normalizer.normalize_with_diagnostics(
        "setup"
    ).text == factory_normalizer("setup")


def test_english_diagnostics_match_call_and_report_rules():
    normalizer = EnglishTextNormalizer(contraction_expansion_mode="conservative")
    text = "he's ready; setup today, $12"
    result = normalizer.normalize_with_diagnostics(text)

    assert result.text == normalizer(text)
    categories = [event.category for event in result.events]
    assert "ambiguous_expression_preserved" in categories
    assert "potentially_ambiguous_replacement_applied" in categories
    assert "removed_content" in categories
    assert all(event.input_span is None for event in result.events)
    repeated = normalizer.normalize_with_diagnostics("setup setup")
    setup_events = [event for event in repeated.events if event.original == "setup"]
    assert len(setup_events) == 2
    assert all(event.input_span is None for event in setup_events)

    disabled = EnglishTextNormalizer(
        use_replacers=False,
        standardize_numbers_digits_to_words=False,
    ).normalize_with_diagnostics("gonna")
    assert disabled.text == "gonna"
    assert not any(
        event.category == "potentially_ambiguous_replacement_applied"
        for event in disabled.events
    )


def test_config_export_rejects_runtime_customization():
    normalizer = EnglishTextNormalizer()
    normalizer.replacers[r"\bcustom\b"] = "changed"
    with pytest.raises(ValueError, match="replacers"):
        normalizer.get_config()


def test_numeric_diagnostics_come_from_number_normalizer_decisions():
    forward = EnglishTextNormalizer(
        standardize_numbers_words_to_digits=True,
        standardize_numbers_digits_to_words=False,
    )
    unsupported = forward.normalize_with_diagnostics("amount 1,2,3")
    assert unsupported.text == "amount 1,2,3"
    assert any(
        event.category == "unsupported_numeric_expression_preserved"
        and event.stage == "english_word_to_digits"
        for event in unsupported.events
    )

    reverse = EnglishTextNormalizer(
        standardize_numbers_words_to_digits=False,
        standardize_numbers_digits_to_words=True,
    )
    leading_zero = reverse.normalize_with_diagnostics("012")
    assert leading_zero.text == "012"
    assert any(event.rule == "leading_zero_number" for event in leading_zero.events)
    valid = reverse.normalize_with_diagnostics("12")
    assert valid.text == "twelve"
    assert not any(
        event.category == "unsupported_numeric_expression_preserved"
        for event in valid.events
    )


def test_non_english_config_and_diagnostics_are_available():
    normalizer = SpanishTextNormalizer(standardize_numbers_digits_to_words=False)
    config = json.loads(json.dumps(normalizer.get_config(), ensure_ascii=False))
    restored = SpanishTextNormalizer(**config)
    assert restored("hola 12") == normalizer("hola 12")
    result = normalizer.normalize_with_diagnostics("hola")
    assert result.text == normalizer("hola")


def test_multilingual_config_and_diagnostic_routing():
    normalizer = MultilingualTextNormalizer(
        max_normalizers=2,
        remove_punctuation=False,
        contraction_expansion_mode="conservative",
        normalizer_options={"uzb": {"script": "cyrillic"}},
        standardize_numbers_digits_to_words=False,
    )
    config = json.loads(json.dumps(normalizer.get_config(), ensure_ascii=False))
    restored = MultilingualTextNormalizer(**config)
    text = "he's ready"
    result = normalizer.normalize_with_diagnostics(text, "eng")

    assert result.text == normalizer(text, "eng") == restored(text, "eng")
    assert result.events
    assert "normalizers" not in config
    assert "max_normalizers" in config
    assert config["normalizer_options"] == {"uzb": {"script": "cyrillic"}}
    assert "normalizers" not in normalizer.get_config()
    spanish_result = normalizer.normalize_with_diagnostics("hola", "spa")
    assert spanish_result.text == normalizer("hola", "spa")


def test_multilingual_diagnostics_reuse_and_respect_lru_cache():
    normalizer = MultilingualTextNormalizer(max_normalizers=1)
    first = normalizer._get_normalizer("eng", None, None)
    assert normalizer.normalize_with_diagnostics("setup", "eng").text
    assert normalizer._get_normalizer("eng", None, None) is first

    normalizer("one", "uzb")
    assert len(normalizer.normalizers) == 1
    recreated = normalizer._get_normalizer("eng", None, None)
    assert recreated is not first
    assert len(normalizer.normalizers) == 1


def test_multilingual_config_rejects_customized_cached_english_normalizer():
    normalizer = MultilingualTextNormalizer()
    normalizer("hello", "eng")
    cached = next(iter(normalizer.normalizers.values()))
    cached.replacers[r"\bcustom\b"] = "changed"

    with pytest.raises(ValueError, match="replacers"):
        normalizer.get_config()
