from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
from jsonargparse import ArgumentParser

from hyperion.bin.prepare_data import DataPrep
from hyperion.data_prep import ADD2022DataPrep, ADD2023DataPrep
from hyperion.utils import HyperDataset

ADD22_PARTITIONS = {
    "train": ("ADD_train_dev/train", "ADD_train_dev/label/train_label.txt"),
    "dev": ("ADD_train_dev/dev", "ADD_train_dev/label/dev_label.txt"),
    "eval_t1": ("track1_test/track1test", "track1_test/track1_label.txt"),
    "eval_t3r1": (
        "track3_test/R1/track3test_data/track3test",
        "track3_test/R1/track3_R1_label.txt",
    ),
    "eval_t3r2": (
        "track3_test/R2/track32test_data/track32test",
        "track3_test/R2/track3_R2_label.txt",
    ),
}
ADD23_PARTITIONS = {
    "train": (
        "track1_2_train/Track1.2/train/wav",
        "track1_2_train/Track1.2/train/label.txt",
        None,
    ),
    "dev": (
        "track1_2_dev/Track1.2/dev/wav",
        "track1_2_dev/Track1.2/dev/label.txt",
        None,
    ),
    "eval_t1r1": (
        "T1R1_data/Track1.2/testR1/wav",
        "T1R1_data/Track1.2/testR1/label.txt",
        "T1R1_data/Track1.2/testR1/log.txt",
    ),
    "eval_t1r2": (
        "T1R2_data/Track1.2/testR2/wav",
        "T1R2_data/Track1.2/testR2/label.txt",
        "T1R2_data/Track1.2/testR2/log.txt",
    ),
}


def _write_wav(path: Path, sample_rate: int = 16000, duration: float = 0.1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(
        path, np.zeros(round(sample_rate * duration), dtype=np.float32), sample_rate
    )


def _build_corpus(root: Path, partitions, rows, add2022: bool) -> Path:
    for condition, (audio_rel, label_rel, *optional_log) in partitions.items():
        names_and_labels = rows[condition]
        audio_dir = root / audio_rel
        label_path = root / label_rel
        label_path.parent.mkdir(parents=True, exist_ok=True)
        if condition == "eval_t3r2":
            label_path.write_text(
                "\ufeff"
                + "".join(
                    f"{name} {label} {group}\n"
                    for name, label, group in names_and_labels
                ),
                encoding="utf-8",
            )
        else:
            label_path.write_text(
                "\ufeff"
                + "".join(f"{name} {label}\n" for name, label in names_and_labels),
                encoding="utf-8",
            )
        for row in names_and_labels:
            _write_wav(audio_dir / row[0], 22050 if row[1] == "genuine" else 16000)
        if optional_log and optional_log[0] is not None:
            log_path = root / optional_log[0]
            log_path.write_text(
                "".join(
                    f"{name} {source}\n"
                    for name, source in rows.get(f"{condition}_log", [])
                ),
                encoding="utf-8",
            )
    return root


@pytest.fixture
def add2022_corpus(tmp_path: Path) -> Path:
    rows = {
        "train": [("ADD_T_00000000.wav", "genuine"), ("ADD_T_00000001.wav", "fake")],
        "dev": [("ADD_D_00000000.wav", "genuine"), ("ADD_D_00000001.wav", "fake")],
        "eval_t1": [
            ("ADD_E1_00000000.wav", "genuine"),
            ("ADD_E1_00000001.wav", "fake"),
        ],
        "eval_t3r1": [
            ("ADD_E3_00000000.wav", "genuine"),
            ("ADD_E3_00000001.wav", "fake"),
        ],
        "eval_t3r2": [
            ("ADD_E3_00000000.wav", "genuine", "0"),
            ("ADD_E3_00000001.wav", "fake", "12"),
        ],
    }
    return _build_corpus(tmp_path / "add22", ADD22_PARTITIONS, rows, True)


@pytest.fixture
def add2023_corpus(tmp_path: Path) -> Path:
    rows = {
        "train": [
            ("ADD2023_T1.2_T_00000000.wav", "genuine"),
            ("ADD2023_T1.2_T_00000001.wav", "fake"),
        ],
        "dev": [
            ("ADD2023_T1.2_D_00000000.wav", "genuine"),
            ("ADD2023_T1.2_D_00000001.wav", "fake"),
        ],
        "eval_t1r1": [
            ("ADD2023_T1.2R1_E_00000000.wav", "genuine"),
            ("ADD2023_T1.2R1_E_00000001.wav", "fake"),
        ],
        "eval_t1r2": [
            ("ADD2023_T1.2R2_E_00000000.wav", "genuine"),
            ("ADD2023_T1.2R2_E_00000001.wav", "fake"),
        ],
        "eval_t1r1_log": [
            ("ADD2023_T1.2R1_E_00000000.wav", "source_real.wav"),
            ("ADD2023_T1.2R1_E_00000001.wav", "source_gen_wavernn.wav"),
        ],
        "eval_t1r2_log": [
            ("ADD2023_T1.2R2_E_00000000.wav", "source_real.wav"),
            ("ADD2023_T1.2R2_E_00000001.wav", "F03_LPCNet_0001.wav"),
        ],
    }
    return _build_corpus(tmp_path / "add23", ADD23_PARTITIONS, rows, False)


def _load(prep_class, corpus: Path, output: Path, **kwargs) -> HyperDataset:
    prep_class(corpus, output, num_threads=2, **kwargs).prepare()
    return HyperDataset.load(output, lazy=False)


def test_add_registration_cli_and_validation() -> None:
    assert DataPrep.registry["add2022"] is ADD2022DataPrep
    assert DataPrep.registry["add2023"] is ADD2023DataPrep
    for prep_class in (ADD2022DataPrep, ADD2023DataPrep):
        parser = ArgumentParser()
        prep_class.add_class_args(parser)
        args = parser.parse_args(
            ["--corpus-dir", "/tmp/in", "--output-dir", "/tmp/out"]
        )
        assert args.subset == "all"
        with pytest.raises(ValueError, match="num_threads"):
            prep_class("/tmp/in", "/tmp/out", num_threads=0)
    with pytest.raises(ValueError, match="subset"):
        ADD2022DataPrep("/tmp/in", "/tmp/out", subset="bad")


def test_add2022_round_ids_protocol_groups_bandwidth_and_trials(
    add2022_corpus: Path, tmp_path: Path
) -> None:
    dataset = _load(
        ADD2022DataPrep,
        add2022_corpus,
        tmp_path / "prepared",
        subset="all",
        target_sample_freq=8000,
    )
    segments = dataset.segments().df
    recordings = dataset.recordings().df
    r1_id = "add2022-eval_t3r1-ADD_E3_00000000"
    r2_id = "add2022-eval_t3r2-ADD_E3_00000000"
    assert r1_id in segments.index and r2_id in segments.index
    assert r1_id != r2_id
    assert segments.loc[r2_id, "protocol_group"] == "0"
    assert segments.loc["add2022-eval_t3r2-ADD_E3_00000001", "protocol_group"] == "12"
    assert segments.loc[r1_id, "original_spoof_det"] == "bonafide"
    assert segments.loc[r1_id, "spoof_det"] == "bonafide"
    fake = "add2022-eval_t3r2-ADD_E3_00000001"
    assert segments.loc[fake, "original_spoof_det"] == "spoof"
    assert segments.loc[fake, "spoof_det"] == "spoof"
    assert pd.isna(segments.loc[fake, "vocoder"])
    assert "vocoder" not in dict(dataset.classes())
    assert pd.isna(segments.loc[fake, "vocoder_resynth"])
    assert segments.loc[r1_id, "vocoder_resynth"] == "N"
    assert segments.loc[r1_id, "original_bandwidth"] == 11025
    assert recordings.loc[r1_id, "sample_freq"] == 22050
    assert recordings.loc[r1_id, "target_sample_freq"] == 8000
    assert set(dict(dataset.trials())) == {
        f"trials_{label}_{condition}"
        for label in ("spoof_det", "original_spoof_det")
        for condition in ("dev", "eval_t1", "eval_t3r1", "eval_t3r2")
    }
    key = dict(dataset.trials())["trials_spoof_det_eval_t3r1"]
    expected = segments.loc[key.seg_set, "spoof_det"].eq("bonafide").to_numpy()
    np.testing.assert_array_equal(key.tar[0], expected)
    assert (tmp_path / "prepared" / ".done").is_file()


def test_add2022_arena_selection_and_single_subset_ids(
    add2022_corpus: Path, tmp_path: Path
) -> None:
    arena = _load(
        ADD2022DataPrep, add2022_corpus, tmp_path / "arena", subset="eval_arena"
    )
    arena_segments = arena.segments().df
    assert set(arena_segments.condition) == {"eval_t1", "eval_t3r2"}
    single = _load(
        ADD2022DataPrep,
        add2022_corpus,
        tmp_path / "single",
        subset="eval_t3r2",
    )
    assert set(single.segments().df.index).issubset(arena_segments.index)


def test_add2022_missing_files_are_skipped_before_audio_inspection(
    add2022_corpus: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    missing = add2022_corpus / ADD22_PARTITIONS["train"][0] / "ADD_T_00000001.wav"
    missing.unlink()
    dataset = _load(
        ADD2022DataPrep, add2022_corpus, tmp_path / "prepared", subset="train"
    )
    assert list(dataset.segments().df.index) == ["add2022-train-ADD_T_00000000"]
    assert "missing audio" in caplog.text

    (add2022_corpus / ADD22_PARTITIONS["train"][0] / "ADD_T_00000000.wav").unlink()
    with pytest.raises(ValueError, match="no usable audio"):
        ADD2022DataPrep(add2022_corpus, tmp_path / "empty", subset="train")._discover()


@pytest.mark.parametrize(
    "bad_line, message",
    [
        ("../escape.wav fake", "unsafe audio filename"),
        ("same.wav fake\nsame.wav fake", "duplicate filename"),
        ("one.wav unknown", "unsupported label"),
        ("one.wav fake extra", "expected 2 fields"),
    ],
)
def test_add2022_rejects_bad_protocol(
    add2022_corpus: Path, bad_line: str, message: str
) -> None:
    path = add2022_corpus / ADD22_PARTITIONS["train"][1]
    path.write_text(bad_line, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        ADD2022DataPrep(
            add2022_corpus, add2022_corpus / "out", subset="train"
        )._discover()


def test_add2023_source_mapping_and_unresolved_attack_semantics(
    add2023_corpus: Path, tmp_path: Path
) -> None:
    dataset = _load(
        ADD2023DataPrep,
        add2023_corpus,
        tmp_path / "prepared",
        subset="eval_arena",
    )
    segments = dataset.segments().df
    wavernn_id = "add2023-eval_t1r1-ADD2023_T1.2R1_E_00000001"
    lpcnet_id = "add2023-eval_t1r2-ADD2023_T1.2R2_E_00000001"
    assert segments.loc[wavernn_id, "source_utterance"] == "source_gen_wavernn.wav"
    assert segments.loc[wavernn_id, "vocoder"] == "WaveRNN"
    assert segments.loc[lpcnet_id, "vocoder"] == "LPCNet"
    assert pd.isna(segments.loc[wavernn_id, "spoof_method"])
    assert pd.isna(segments.loc[wavernn_id, "acoustic_system"])
    assert "spoof_method" not in dict(dataset.classes())
    assert "acoustic_system" not in dict(dataset.classes())
    assert segments.loc[wavernn_id, "spoof_det"] == "spoof"
    assert pd.isna(segments.loc[wavernn_id, "vocoder_resynth"])
    assert segments.loc[wavernn_id, "neural_codec_resynth"] == "N"
    assert (
        segments.loc[
            "add2023-eval_t1r1-ADD2023_T1.2R1_E_00000000", "original_bandwidth"
        ]
        == 11025
    )
    trials = dict(dataset.trials())
    assert "trials_original_spoof_det_eval_t1r1" in trials
    assert set(segments.condition) == {"eval_t1r1", "eval_t1r2"}


def test_add2023_all_selection_has_stable_ids_and_train_has_no_trials(
    add2023_corpus: Path, tmp_path: Path
) -> None:
    all_ds = _load(ADD2023DataPrep, add2023_corpus, tmp_path / "all", subset="all")
    train_ds = _load(
        ADD2023DataPrep, add2023_corpus, tmp_path / "train", subset="train"
    )
    assert set(train_ds.segments().df.index).issubset(all_ds.segments().df.index)
    assert dict(train_ds.trials()) == {}
    assert all_ds.segments().df.subset.value_counts().to_dict() == {
        "eval": 4,
        "train": 2,
        "dev": 2,
    }


def test_add2023_missing_audio_and_duplicate_log_are_reported(
    add2023_corpus: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    audio = (
        add2023_corpus
        / ADD23_PARTITIONS["eval_t1r1"][0]
        / "ADD2023_T1.2R1_E_00000001.wav"
    )
    audio.unlink()
    metadata = ADD2023DataPrep(
        add2023_corpus, tmp_path / "missing", subset="eval_t1r1"
    )._discover()
    assert len(metadata) == 1
    assert "missing audio" in caplog.text

    log_path = add2023_corpus / ADD23_PARTITIONS["eval_t1r1"][2]
    log_path.write_text(
        "ADD2023_T1.2R1_E_00000000.wav one.wav\nADD2023_T1.2R1_E_00000000.wav two.wav\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate mapping"):
        ADD2023DataPrep(
            add2023_corpus, tmp_path / "duplicate", subset="eval_t1r1"
        )._discover()


def test_add2023_missing_optional_log_and_corrupt_audio(
    add2023_corpus: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    log_path = add2023_corpus / ADD23_PARTITIONS["eval_t1r1"][2]
    log_path.unlink()
    metadata = ADD2023DataPrep(
        add2023_corpus, tmp_path / "without_log", subset="eval_t1r1"
    )._discover()
    assert "source_utterance" not in metadata
    assert "source mapping is missing" in caplog.text

    corrupt = (
        add2023_corpus / ADD23_PARTITIONS["train"][0] / "ADD2023_T1.2_T_00000000.wav"
    )
    corrupt.write_bytes(b"not a wav")
    with pytest.raises(RuntimeError, match="Could not inspect ADD 2023 audio"):
        ADD2023DataPrep(
            add2023_corpus, tmp_path / "corrupt", subset="train", num_threads=1
        ).prepare()
