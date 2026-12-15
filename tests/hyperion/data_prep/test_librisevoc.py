from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
from jsonargparse import ArgumentParser

from hyperion.bin.prepare_data import DataPrep
from hyperion.data_prep import LibriSeVocDataPrep
from hyperion.utils import HyperDataset

SPLITS = {
    "train": ["0100_0001_000001_000001", "0200_0002_000002_000002"],
    "dev": ["0300_0003_000003_000003"],
    "eval": ["0400_0004_000004_000004"],
}
CONDITIONS = (
    "gt",
    "wavenet",
    "wavernn",
    "wavegrad",
    "diffwave",
    "melgan",
    "parallel_wave_gan",
)


def _write_wav(path: Path, sample_rate: int = 24000, duration: float = 0.2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(
        path,
        np.zeros(round(sample_rate * duration), dtype=np.float32),
        sample_rate,
    )


def _write_protocols(root: Path, splits=SPLITS) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for split, name in (
        ("train", "train.txt"),
        ("dev", "dev.txt"),
        ("eval", "test.txt"),
    ):
        entries = splits.get(split, [])
        (root / name).write_text(
            "".join(f"{source_id}.wav\n" for source_id in entries),
            encoding="utf-8",
        )


@pytest.fixture
def librisevoc_corpus(tmp_path: Path) -> Path:
    root = tmp_path / "LibriSeVoc"
    _write_protocols(root)
    for condition in CONDITIONS:
        for split, source_ids in SPLITS.items():
            for source_id in source_ids:
                suffix = "" if condition == "gt" else "_gen"
                sample_rate = (
                    22050
                    if condition == "gt" and source_id == SPLITS["dev"][0]
                    else 24000
                )
                duration = 0.2 if condition == "gt" else 0.25
                _write_wav(
                    root / condition / f"{source_id}{suffix}.wav",
                    sample_rate,
                    duration,
                )
    return root


def _prepare(root: Path, output: Path, **kwargs) -> HyperDataset:
    LibriSeVocDataPrep(root, output, num_threads=2, **kwargs).prepare()
    return HyperDataset.load(output, lazy=False)


def test_librisevoc_registration_and_cli() -> None:
    assert DataPrep.registry["librisevoc"] is LibriSeVocDataPrep
    parser = ArgumentParser()
    LibriSeVocDataPrep.add_class_args(parser)
    args = parser.parse_args(["--corpus-dir", "/tmp/in", "--output-dir", "/tmp/out"])
    assert args.subset == "all"
    assert args.protocol_dir is None
    assert parser.get_defaults()["subset"] == "all"


def test_librisevoc_protocol_dir_override(
    librisevoc_corpus: Path, tmp_path: Path
) -> None:
    protocol_dir = tmp_path / "protocols"
    _write_protocols(protocol_dir)
    prep = LibriSeVocDataPrep(
        librisevoc_corpus,
        tmp_path / "out",
        protocol_dir=protocol_dir,
    )
    assert prep.protocol_dir == protocol_dir
    assert prep._read_protocols() == SPLITS


def test_librisevoc_all_metadata_trials_and_split_id_stability(
    librisevoc_corpus: Path, tmp_path: Path
) -> None:
    all_ds = _prepare(
        librisevoc_corpus,
        tmp_path / "all",
        subset="all",
        target_sample_freq=8000,
    )
    segments = all_ds.segments().df
    recordings = all_ds.recordings().df
    assert len(segments) == len(recordings) == 28
    assert segments.index.is_unique
    assert segments.index.str.startswith("librisevoc-").all()
    assert segments.subset.value_counts().to_dict() == {
        "train": 14,
        "dev": 7,
        "eval": 7,
    }
    assert set(segments.spoof_det) == {"bonafide"}
    assert segments.original_spoof_det.value_counts().to_dict() == {
        "spoof": 24,
        "bonafide": 4,
    }
    assert segments.source_type.eq("read_speech").all()
    assert segments.neural_codec_resynth.eq("N").all()
    assert segments.neural_codec_type.isna().all()
    assert segments.spoof_system.isna().all()
    assert segments.spoof_method.isna().all()
    assert segments.spoof_access.isna().all()
    assert segments.acoustic_system.isna().all()
    assert segments.original_bandwidth.eq(12000).sum() == 27

    source_id = SPLITS["dev"][0]
    original_id = f"librisevoc-gt-{source_id}"
    resynth_id = f"librisevoc-diffwave-{source_id}"
    assert segments.loc[original_id, "speaker"] == "libri-0300"
    assert segments.loc[resynth_id, "speaker"] == "libri-0300"
    assert segments.loc[original_id, "source_utterance_id"] == source_id
    assert segments.loc[resynth_id, "original_segment"] == f"{source_id}_gen"
    assert segments.loc[original_id, "vocoder_resynth"] == "N"
    assert segments.loc[resynth_id, "vocoder_resynth"] == "Y"
    assert segments.loc[resynth_id, "vocoder"] == "DiffWave"
    assert segments.loc[resynth_id, "vocoder_used"] == "Y"
    assert segments.loc[original_id, "vocoder_used"] == "N"
    assert segments.neural_codec_used.eq("N").all()
    assert segments.loc[original_id, "original_spoof_det"] == "bonafide"
    assert segments.loc[resynth_id, "original_spoof_det"] == "spoof"
    assert segments.loc[original_id, "duration"] == pytest.approx(0.2, abs=1 / 22050)
    assert segments.loc[resynth_id, "duration"] == pytest.approx(0.25, abs=1 / 24000)
    assert segments.loc[original_id, "original_bandwidth"] == 11025
    assert recordings.loc[original_id, "sample_freq"] == 22050
    assert recordings.loc[original_id, "target_sample_freq"] == 8000

    trials = dict(all_ds.trials())
    assert set(trials) == {
        "trials_vocoder_resynth_dev",
        "trials_vocoder_resynth_eval",
        *(
            f"trials_vocoder_resynth_{split}_{condition}"
            for split in ("dev", "eval")
            for condition in CONDITIONS[1:]
        ),
    }
    assert not any(name.startswith("trials_spoof_det") for name in trials)
    key = trials["trials_vocoder_resynth_dev"]
    assert list(key.model_set) == ["non_resynth"]
    expected_targets = segments.loc[key.seg_set, "vocoder_resynth"].eq("N").to_numpy()
    np.testing.assert_array_equal(key.tar[0], expected_targets)
    np.testing.assert_array_equal(key.non[0], ~expected_targets)
    diffwave = trials["trials_vocoder_resynth_dev_diffwave"]
    assert set(segments.loc[diffwave.seg_set, "condition"]) == {"gt", "diffwave"}

    train_ds = _prepare(librisevoc_corpus, tmp_path / "train", subset="train")
    train_segments = train_ds.segments().df
    assert set(train_segments.index) == set(segments.index[segments.subset.eq("train")])
    assert dict(train_ds.trials()) == {}
    assert (tmp_path / "all" / ".done").is_file()


def test_librisevoc_kaldi_ids_align_in_recordings_and_trials(
    librisevoc_corpus: Path, tmp_path: Path
) -> None:
    dataset = _prepare(
        librisevoc_corpus,
        tmp_path / "prepared",
        subset="dev",
        use_kaldi_ids=True,
    )
    segments = dataset.segments().df
    recordings = dataset.recordings().df
    expected_id = f"libri-0300-librisevoc-gt-{SPLITS['dev'][0]}"
    assert expected_id in segments.index
    assert expected_id in recordings.index
    assert expected_id in dict(dataset.trials())["trials_vocoder_resynth_dev"].seg_set


def test_librisevoc_missing_expected_audio_is_skipped(
    librisevoc_corpus: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    source_id = SPLITS["eval"][0]
    (librisevoc_corpus / "melgan" / f"{source_id}_gen.wav").unlink()
    dataset = _prepare(librisevoc_corpus, tmp_path / "prepared", subset="eval")
    segments = dataset.segments().df
    assert len(segments) == 6
    assert f"librisevoc-melgan-{source_id}" not in segments.index
    assert "split=eval, condition=melgan" in caplog.text


@pytest.mark.parametrize(
    "split_files, message",
    [
        (
            {
                "train": ["0100_0001_000001_000001"] * 2,
                "dev": ["0300_0003_000003_000003"],
                "eval": ["0400_0004_000004_000004"],
            },
            "Duplicate source utterance",
        ),
        (
            {
                "train": ["0100_0001_000001_000001"],
                "dev": ["0100_0001_000001_000001"],
                "eval": ["0400_0004_000004_000004"],
            },
            "occurs in both train and dev",
        ),
        (
            {
                "train": ["not-a-libri-id"],
                "dev": ["0300_0003_000003_000003"],
                "eval": ["0400_0004_000004_000004"],
            },
            "Malformed LibriSeVoc",
        ),
        (
            {
                "train": ["../0100_0001_000001_000001.wav"],
                "dev": ["0300_0003_000003_000003"],
                "eval": ["0400_0004_000004_000004"],
            },
            "Unsafe LibriSeVoc",
        ),
    ],
)
def test_librisevoc_rejects_invalid_protocols(
    tmp_path: Path, split_files, message: str
) -> None:
    root = tmp_path / "corpus"
    root.mkdir()
    _write_protocols(root, split_files)
    with pytest.raises(ValueError, match=message):
        LibriSeVocDataPrep(root, tmp_path / "out")._read_protocols()


def test_librisevoc_rejects_malformed_and_unlisted_audio(
    librisevoc_corpus: Path, tmp_path: Path
) -> None:
    malformed = librisevoc_corpus / "wavenet" / "unexpected.wav"
    _write_wav(malformed)
    prep = LibriSeVocDataPrep(librisevoc_corpus, tmp_path / "out")
    protocols = prep._read_protocols()
    with pytest.raises(ValueError, match="Malformed LibriSeVoc WAV filename"):
        prep._discover(protocols)

    malformed.unlink()
    unlisted_id = "0500_0005_000005_000005"
    _write_wav(librisevoc_corpus / "gt" / f"{unlisted_id}.wav")
    with pytest.raises(ValueError, match="no released split assignment"):
        prep._discover(protocols)


def test_librisevoc_corrupt_audio_names_file_and_does_not_mark_done(
    librisevoc_corpus: Path, tmp_path: Path
) -> None:
    source_id = SPLITS["eval"][0]
    corrupt = librisevoc_corpus / "gt" / f"{source_id}.wav"
    corrupt.write_bytes(b"not a wav file")
    prep = LibriSeVocDataPrep(
        librisevoc_corpus, tmp_path / "prepared", subset="eval", num_threads=1
    )
    with pytest.raises(RuntimeError, match=corrupt.name):
        prep.prepare()
    assert not (tmp_path / "prepared" / ".done").exists()
