"""Manifest paths must resolve against the dataset before the current directory."""

from pathlib import Path

import pytest

from hyperion.utils import HyperDataset


def test_dataset_manifest_takes_priority_over_same_named_cwd_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset_dir = tmp_path / "corpus" / "dev"
    dataset_dir.mkdir(parents=True)
    (dataset_dir / "dataset.yaml").write_text(
        "segments: segments.csv\nclasses:\n  neural_codec_type: neural_codec_type.csv\n"
    )
    (dataset_dir / "segments.csv").write_text("id\nsegment\n")
    (dataset_dir / "neural_codec_type.csv").write_text("id\nEnCodec\n")
    (tmp_path / "neural_codec_type.csv").write_text("unrelated\nsummary,not,a,class\n")
    monkeypatch.chdir(tmp_path)

    dataset = HyperDataset.load("corpus/dev")
    assert set(dataset.classes_value("neural_codec_type").df.index) == {"EnCodec"}


def test_resolve_file_path_retains_working_directory_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "shared").mkdir()
    (tmp_path / "shared" / "labels.csv").write_text("id\nlabel\n")
    assert HyperDataset.resolve_file_path("corpus", "shared/labels.csv") == Path(
        "shared/labels.csv"
    )
    (tmp_path / "missing.csv").write_text("id\nunrelated\n")
    assert HyperDataset.resolve_file_path("corpus", "missing.csv") == Path(
        "corpus/missing.csv"
    )
