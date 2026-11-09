import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
from jsonargparse import ArgumentParser

from hyperion.bin.prepare_data import DataPrep
from hyperion.data_prep import FakeOrRealDataPrep
from hyperion.utils import HyperDataset

SOURCE_SPLITS = {"train": "training", "dev": "validation", "eval": "testing"}


def _write_wav(path: Path, sample_rate: int = 16000, channels: int = 1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    audio = np.zeros((sample_rate // 10, channels), dtype=np.float32)
    sf.write(path, audio, sample_rate)


def _write_mp3(path: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("ffmpeg is needed to create an MP3 fixture")
    wav_path = path.with_name(path.stem + "_mp3_source.wav")
    _write_wav(wav_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [ffmpeg, "-loglevel", "error", "-y", "-i", str(wav_path), str(path)],
        check=True,
    )
    wav_path.unlink()


@pytest.fixture
def fake_or_real_corpus(tmp_path: Path) -> Path:
    root = tmp_path / "for-original"
    for split in SOURCE_SPLITS.values():
        _write_wav(root / split / "fake" / "same.wav", 16000)
        _write_wav(root / split / "real" / "same.wav", 24000, channels=2)
        (root / split / "fake" / "README.txt").write_text("ignore me")
    _write_mp3(root / "training" / "fake" / "same.mp3")
    _write_wav(root / "training" / "real" / "fake_named_but_real.wav", 16000)
    return root


def _prepare(root: Path, output: Path, subset: str = "all", **kwargs):
    prep = FakeOrRealDataPrep(root, output, subset=subset, num_threads=1, **kwargs)
    prep.prepare()
    return HyperDataset.load(output, lazy=False)


def test_fake_or_real_registers_and_cli_arguments() -> None:
    assert DataPrep.registry["fake_or_real"] is FakeOrRealDataPrep
    parser = ArgumentParser()
    FakeOrRealDataPrep.add_class_args(parser)
    assert (
        parser.parse_args(
            ["--corpus-dir", "/tmp/in", "--output-dir", "/tmp/out", "--subset", "dev"]
        ).subset
        == "dev"
    )


def test_fake_or_real_all_metadata_trials_and_round_trip(
    fake_or_real_corpus: Path, tmp_path: Path
) -> None:
    output = tmp_path / "prepared"
    dataset = _prepare(
        fake_or_real_corpus,
        output,
        target_sample_freq=8000,
    )
    segments = dataset.segments().df
    recordings = dataset.recordings().df
    assert len(segments) == len(recordings) == 8
    assert segments.index.is_unique
    assert segments.index.str.startswith("fake_or_real-").all()
    assert set(segments.subset) == {"train", "dev", "eval"}
    assert segments.loc[segments.subset == "train", "spoof_det"].eq("spoof").sum() == 2
    fake_named_real = segments.index.str.contains("fake_named_but_real")
    assert segments.loc[fake_named_real, "spoof_det"].tolist() == ["bonafide"]
    assert segments.loc[segments.spoof_det == "bonafide", "spoof_method"].isna().all()
    assert segments.loc[segments.spoof_det == "bonafide", "spoof_access"].isna().all()
    assert segments.loc[segments.spoof_det == "spoof", "spoof_method"].eq("TTS").all()
    assert segments.loc[segments.spoof_det == "spoof", "spoof_access"].eq("LA").all()
    assert set(segments.language) == {"eng"}
    assert set(segments.dataset) == set(segments.corpusid) == {"fake_or_real"}
    assert set(recordings.target_sample_freq) == {8000}
    assert recordings.loc[segments.index[0], "sample_freq"] in {16000, 24000}
    rate_by_id = recordings.sample_freq.astype(int)
    expected_bandwidth = rate_by_id / 2
    pd.testing.assert_series_equal(
        segments.original_bandwidth.astype(float).sort_index(),
        expected_bandwidth.sort_index().astype(float),
        check_names=False,
    )
    stereo_real_id = next(
        segment_id
        for segment_id in segments.index[segments.spoof_det == "bonafide"]
        if "train-real-same.wav" in segment_id
    )
    assert recordings.loc[stereo_real_id, "duration"] == pytest.approx(0.1)
    assert sf.info(recordings.loc[stereo_real_id, "storage_path"]).channels == 2
    assert set(pd.read_csv(output / "spoof_det.csv").id) == {"bonafide", "spoof"}
    assert set(pd.read_csv(output / "spoof_method.csv").id) == {"TTS"}
    assert set(pd.read_csv(output / "spoof_access.csv").id) == {"LA"}
    assert set(pd.read_csv(output / "language.csv").id) == {"eng"}
    trials = dict(dataset.trials())
    assert set(trials) == {"trials_dev", "trials_eval"}
    for split, key_name in (("dev", "trials_dev"), ("eval", "trials_eval")):
        key = trials[key_name]
        assert list(key.model_set) == ["bonafide"]
        assert set(key.seg_set) == set(segments.index[segments.subset == split])
        split_segments = segments.loc[key.seg_set]
        expected_targets = split_segments.spoof_det.to_numpy() == "bonafide"
        np.testing.assert_array_equal(key.tar[0], expected_targets)
        np.testing.assert_array_equal(key.non[0], ~expected_targets)
    stored = pd.read_csv(
        output / "segments.csv", keep_default_na=False, na_values=[""]
    ).set_index("id")
    assert stored.loc[stored.spoof_det == "bonafide", "spoof_method"].isna().all()
    assert stored.loc[stored.spoof_det == "bonafide", "spoof_access"].isna().all()
    assert (output / ".done").is_file()


@pytest.mark.parametrize("subset,source", SOURCE_SPLITS.items())
def test_fake_or_real_single_split_ids_match_all(
    fake_or_real_corpus: Path,
    tmp_path: Path,
    subset: str,
    source: str,
) -> None:
    all_data = _prepare(fake_or_real_corpus, tmp_path / "all", "all")
    single = _prepare(fake_or_real_corpus, tmp_path / subset, subset)
    all_segments = all_data.segments().df
    single_segments = single.segments().df
    expected = set(all_segments.index[all_segments.subset == subset])
    assert expected == set(single_segments.index)
    subset_ids = all_segments.index[all_segments.subset == subset]
    subset_paths = all_data.recordings().df.loc[subset_ids, "storage_path"]
    assert all(source in path for path in subset_paths)
    if subset == "train":
        assert "trials_dev" not in dict(single.trials())


def test_fake_or_real_unreadable_file_clears_done_marker(
    fake_or_real_corpus: Path, tmp_path: Path
) -> None:
    bad_file = fake_or_real_corpus / "training" / "fake" / "bad.wav"
    bad_file.write_bytes(b"not an audio file")
    output = tmp_path / "broken"
    (output).mkdir()
    (output / ".done").touch()
    prep = FakeOrRealDataPrep(
        fake_or_real_corpus, output, subset="train", num_threads=1
    )
    with pytest.raises(RuntimeError, match="bad.wav"):
        prep.prepare()
    assert not (output / ".done").exists()


def test_fake_or_real_excludes_known_invalid_mp3_files_before_inspection(
    fake_or_real_corpus: Path, tmp_path: Path
) -> None:
    invalid_files = {
        "training": {
            "file13424.mp3": b"",
            "file15746.mp3": b"",
            "file16643.mp3": b"x" * 54,
            "file17407.mp3": b"",
            "file17450.mp3": b"",
            "file19851.mp3": b"x" * 54,
            "file27206.mp3": b"",
            "file27643.mp3": b"",
            "file27839.mp3": b"",
            "file30959.mp3": b"",
            "file31017.mp3": b"x" * 54,
            "file32972.mp3": b"",
            "file5323.mp3": b"",
            "file9875.mp3": b"",
        },
        "validation": {
            "file16165.mp3": b"",
            "file31606.mp3": b"",
        },
    }
    for split, files in invalid_files.items():
        for filename, content in files.items():
            (fake_or_real_corpus / split / "fake" / filename).write_bytes(content)

    dataset = _prepare(fake_or_real_corpus, tmp_path / "prepared", subset="all")

    segments = dataset.segments().df
    assert len(segments) == 8
    for split, files in invalid_files.items():
        subset = "dev" if split == "validation" else "train"
        for filename in files:
            excluded_id = f"fake_or_real-{subset}-fake-{filename}"
            assert excluded_id not in segments.index


def test_fake_or_real_validates_subset_input_and_speaker_id_option(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="subset must be one of"):
        FakeOrRealDataPrep(tmp_path, tmp_path / "bad", subset="validation")
    with pytest.raises(ValueError, match="speaker identities"):
        FakeOrRealDataPrep(tmp_path, tmp_path / "kaldi", use_kaldi_ids=True)
    with pytest.raises(FileNotFoundError, match="corpus directory"):
        FakeOrRealDataPrep(tmp_path / "missing", tmp_path / "missing_out").prepare()
    missing_split = tmp_path / "missing_split"
    (missing_split / "training" / "fake").mkdir(parents=True)
    _write_wav(missing_split / "training" / "fake" / "available.wav")
    with pytest.raises(
        FileNotFoundError, match="Required Fake-or-Real input directory"
    ):
        FakeOrRealDataPrep(
            missing_split, tmp_path / "missing_split_out", subset="train"
        ).prepare()
    root = tmp_path / "empty"
    for split in SOURCE_SPLITS.values():
        for label in ("fake", "real"):
            (root / split / label).mkdir(parents=True)
    with pytest.raises(ValueError, match="No .*WAV or MP3"):
        FakeOrRealDataPrep(root, tmp_path / "empty_out", subset="train").prepare()


def test_fake_or_real_detects_duplicate_generated_ids(
    fake_or_real_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hyperion.data_prep import fake_or_real

    _write_wav(fake_or_real_corpus / "training" / "fake" / "nested" / "other.wav")
    monkeypatch.setattr(fake_or_real, "quote", lambda value, safe="": "duplicate.wav")
    prep = FakeOrRealDataPrep(
        fake_or_real_corpus, tmp_path / "duplicates", subset="train", num_threads=1
    )
    with pytest.raises(ValueError, match="Duplicate generated"):
        prep._discover_audio()
