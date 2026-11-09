"""LibriSpeech split name compatibility tests."""

from pathlib import Path

from hyperion.data_prep.librispeech import LibriSpeechDataPrep


def test_train_other_500_maps_to_speaker_metadata_label() -> None:
    """The legacy CLI name still resolves to the standard 500-hour split."""
    assert LibriSpeechDataPrep._metadata_subset("train-other-500") == "train-other-500"
    assert LibriSpeechDataPrep._metadata_subset("train-other") == "train-other-500"


def test_legacy_train_other_resolves_standard_corpus_directory(tmp_path: Path) -> None:
    """The old CLI name still reads the standard train-other-500 directory."""
    prep = LibriSpeechDataPrep(tmp_path, "train-other", tmp_path / "out")
    assert prep._corpus_subset_dir() == tmp_path / "train-other-500"
