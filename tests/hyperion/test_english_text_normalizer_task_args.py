"""Task presets register complete, overridable constructor configurations."""

import argparse
import inspect

import pytest
from jsonargparse import ArgumentParser

from hyperion.text_norm import EnglishTextNormalizer


@pytest.mark.parametrize("task", ["wer", "asr", "tts"])
@pytest.mark.parametrize("prefix", [None, "text_normalizer"])
def test_task_parser_constructor_configuration(task, prefix):
    parser = ArgumentParser(exit_on_error=False)
    getattr(EnglishTextNormalizer, f"add_{task}_class_args")(parser, prefix)
    args = parser.parse_args([])
    config = (args if prefix is None else args[prefix]).as_dict()
    assert set(config) == set(inspect.signature(EnglishTextNormalizer).parameters)
    normalizer = EnglishTextNormalizer(**config)
    sample = "I'm gonna pay $12. Uh (aside)."
    expected = {
        "wer": "i am going to pay twelve dollars",
        "asr": "i'm gonna pay twelve dollars uh aside",
        "tts": sample,
    }
    assert normalizer(sample) == expected[task]
    if task == "wer":
        assert normalizer.get_config() == EnglishTextNormalizer().get_config()
    else:
        assert config["unicode_normalization"] == "NFC"
        assert config["contraction_expansion_mode"] == "conservative"
        assert config["abbreviation_expansion_mode"] == "conservative"


def test_task_options_can_override_presets_and_load_nested_yaml(tmp_path):
    parser = ArgumentParser(exit_on_error=False)
    EnglishTextNormalizer.add_asr_class_args(parser, "normalizer")
    args = parser.parse_args(
        [
            "--normalizer.expand-contractions",
            '--normalizer={"standardize_numbers_digits_to_words":false}',
            "--normalizer.standardize-numbers-words-to-digits",
            "--normalizer.unicode-normalization=NFKC",
            "--normalizer.abbreviation-expansion-mode=legacy",
            '--normalizer.annotation-replacements={"[noise]":""}',
        ]
    )
    normalizer = EnglishTextNormalizer(**args.normalizer.as_dict())
    assert normalizer("I'm paying twelve dollars [noise]") == "i am paying $12"
    assert normalizer.abbreviation_expansion_mode == "legacy"

    path = tmp_path / "tts.yaml"
    path.write_text(
        "normalizer:\n  lowercase: true\n  standardize_numbers_digits_to_words: true\n"
        '  annotation_replacements:\n    "[noise]": "<noise>"\n',
        encoding="utf-8",
    )
    tts_parser = ArgumentParser(exit_on_error=False)
    EnglishTextNormalizer.add_tts_class_args(tts_parser, "normalizer")
    configured = tts_parser.parse_path(path)
    tts = EnglishTextNormalizer(**configured.normalizer.as_dict())
    assert tts("Pay $12! [noise]") == "pay twelve dollars! <noise>"


def test_task_parser_validates_choices_and_number_direction_conflict():
    parser = ArgumentParser(exit_on_error=False)
    EnglishTextNormalizer.add_wer_class_args(parser)
    with pytest.raises(
        argparse.ArgumentError, match="unicode_normalization|unicode-normalization"
    ):
        parser.parse_args(["--unicode-normalization=invalid"])
    config = parser.parse_args(["--standardize-numbers-words-to-digits"]).as_dict()
    with pytest.raises(ValueError, match="mutually exclusive"):
        EnglishTextNormalizer(**config)
