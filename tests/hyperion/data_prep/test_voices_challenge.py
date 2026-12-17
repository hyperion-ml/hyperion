from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
from jsonargparse import ArgumentParser

from hyperion.data_prep import DataPrep, VoicesChallengeDataPrep
from hyperion.utils import HyperDataset


@pytest.fixture
def voices_release(tmp_path: Path) -> Path:
    """Create a small official-layout release for both speaker protocols."""
    root = tmp_path / "VOiCES_challenge"
    post_eval = root / "VOiCES_challenge_2019_post-eval-release"
    post_eval.mkdir(parents=True)
    eval_sid = post_eval / "VOiCES_challenge_2019_eval.SID"
    for subset in ("dev", "eval"):
        if subset == "dev":
            audio_dir = root / "Development_Data/Speaker_Recognition"
            lists = audio_dir / "sid_dev_lists_and_keys"
            conditions = [
                "rm1-none-sp0154-ch123998-sg0011-mc01-stu-clo-dg080",
                "rm1-none-sp0154-ch123998-sg0018-mc03-stu-mid-dg110",
                "rm2-musi-sp0154-ch123998-sg0020-mc12-lav-wal-dg090",
                "rm2-tele-sp3446-ch144019-sg0006-mc09-lav-tbo-dg120",
            ]
            key = lists / "dev-trial-keys.lst"
        else:
            audio_dir = root / "Speaker_Recognition"
            lists = audio_dir / "sid_eval_lists"
            conditions = [
                "src-sp0154-ch123998-sg0011",
                "rm3-none-sp0154-ch123998-sg0018-mc01-stu-clo-dg110",
                "rm4-babb-sp0154-ch123998-sg0020-mc12-lav-wal-dg090",
                "rm4-tele-sp3446-ch144019-sg0006-mc09-lav-tbo-dg120",
            ]
            key = eval_sid.with_suffix(".SID.trial-keys.lst")
        lists.mkdir(parents=True)
        originals = [f"Lab41-SRI-VOiCES-{condition}.wav" for condition in conditions]
        if subset == "dev":
            paths = [
                f"sid_dev/{speaker}/{original}"
                for speaker, original in zip(
                    ("sp0154", "sp0154", "sp0154", "sp3446"), originals
                )
            ]
        else:
            blind = [f"VOiCES_2019_Challenge_SID_eval_{i:04d}" for i in range(1, 5)]
            paths = [f"sid_eval/{identifier}.wav" for identifier in blind]
            eval_sid.with_suffix(".SID.map").write_text(
                "".join(
                    f"{identifier} {original}\n"
                    for identifier, original in zip(blind, originals)
                )
            )
        for i, path in enumerate(paths):
            wav = audio_dir / path
            wav.parent.mkdir(parents=True, exist_ok=True)
            sf.write(wav, np.zeros(320 + i * 160), 16000)

        models = [Path(path).stem for path in paths[:2]]
        (lists / f"{subset}-enroll.lst").write_text(
            "".join(f"{model} {path}\n" for model, path in zip(models, paths))
        )
        (lists / f"{subset}-test.lst").write_text("\n".join(paths[2:]) + "\n")
        pairs = [
            (models[0], paths[2], "tgt"),
            (models[1], paths[2], "tgt"),
            (models[0], paths[3], "imp"),
        ]
        (lists / f"{subset}-trial.lst").write_text(
            "".join(f"{model} {path}\n" for model, path, _ in pairs)
        )
        key.write_text(
            "".join(
                f"{model} {path if subset == 'dev' else Path(path).name} {label}\n"
                for model, path, label in pairs
            )
        )
    return root


def test_voices_challenge_cli() -> None:
    assert DataPrep.registry["voices_challenge"] is VoicesChallengeDataPrep
    parser = ArgumentParser()
    VoicesChallengeDataPrep.add_class_args(parser)
    args = parser.parse_args(
        ["--corpus-dir", "/input", "--output-dir", "/output", "--subset", "eval"]
    )
    assert args.subset == "eval"
    assert args.partition is None
    args = parser.parse_args(
        [
            "--corpus-dir",
            "/input",
            "--output-dir",
            "/output",
            "--subset",
            "eval",
            "--partition",
            "enrollment",
        ]
    )
    assert args.partition == "enrollment"


@pytest.mark.parametrize("subset", ["dev", "eval"])
@pytest.mark.parametrize("use_kaldi_ids", [False, True])
def test_voices_round_trip(
    voices_release: Path, tmp_path: Path, subset: str, use_kaldi_ids: bool
) -> None:
    output = tmp_path / "prepared"
    VoicesChallengeDataPrep(
        voices_release,
        subset,
        output,
        use_kaldi_ids=use_kaldi_ids,
        target_sample_freq=8000,
        num_threads=2,
    ).prepare()
    assert pd.read_csv(output / "segments.csv", nrows=0).columns[0] == "id"
    dataset = HyperDataset.load(output, lazy=False)
    segments = dataset.segments().df
    recordings = dataset.recordings().df
    enrollments = dataset.enrollments_value("enrollment").df
    key = dataset.trials_value("trials")
    assert len(segments) == 4
    assert segments.index.equals(recordings.index)
    assert set(segments["speaker"]) == {"libri-154", "libri-3446"}
    assert set(dataset.classes_value("speaker").df.index) == set(segments["speaker"])
    assert set(segments["partition"]) == {"enroll", "test"}
    assert set(segments["subset"]) == {subset}
    assert set(segments["original_bandwidth"]) == {8000}
    assert set(recordings["sample_freq"]) == {16000}
    assert set(recordings["target_sample_freq"]) == {8000}
    assert sorted(segments["duration"]) == pytest.approx([0.02, 0.03, 0.04, 0.05])

    assert set(key.model_set) == set(enrollments.index)
    assert set(key.seg_set) == set(segments.index[segments["partition"] == "test"])
    assert set(enrollments["segmentid"]) == set(
        segments.index[segments["partition"] == "enroll"]
    )
    assert key.tar.sum() == 2
    assert key.non.sum() == 1
    for model, row in enrollments.iterrows():
        segment = row["segmentid"]
        assert segment == (f"libri-154-{model}" if use_kaldi_ids else model)
    if subset == "eval":
        assert set(enrollments.index) == {
            "VOiCES_2019_Challenge_SID_eval_0001",
            "VOiCES_2019_Challenge_SID_eval_0002",
        }
        src = segments.loc[segments["room"] == "src"].iloc[0]
        assert src.source_recording_id.startswith("Lab41-SRI-VOiCES-src-sp0154")
        assert pd.isna(src.mic_id)
        assert set(segments.loc[segments["partition"] == "enroll", "room"]) == {
            "src",
            "rm3",
        }
    assert (output / ".done").is_file()

    for partition, label in (("enrollment", "enroll"), ("test", "test")):
        partition_output = tmp_path / partition
        VoicesChallengeDataPrep(
            voices_release,
            subset,
            partition_output,
            use_kaldi_ids=use_kaldi_ids,
            target_sample_freq=8000,
            num_threads=2,
            partition=partition,
        ).prepare()
        assert pd.read_csv(partition_output / "segments.csv", nrows=0).columns[0] == "id"
        split = HyperDataset.load(partition_output, lazy=False)
        expected = segments.loc[segments["partition"] == label]
        pd.testing.assert_frame_equal(split.segments().df, expected, check_dtype=False)
        pd.testing.assert_frame_equal(
            split.recordings().df, recordings.loc[expected.index]
        )
        assert set(split.classes_value("speaker").df.index) == set(expected["speaker"])
        if partition == "enrollment":
            assert not dict(split.trials())
            pd.testing.assert_frame_equal(
                split.enrollments_value("enrollment").df, enrollments
            )
        else:
            assert not dict(split.enrollments())
            split_key = split.trials_value("trials")
            assert set(split_key.model_set) == set(enrollments.index)
            assert set(split_key.seg_set) == set(expected.index)
            np.testing.assert_array_equal(split_key.model_set, key.model_set)
            np.testing.assert_array_equal(split_key.seg_set, key.seg_set)
            np.testing.assert_array_equal(split_key.tar, key.tar)
            np.testing.assert_array_equal(split_key.non, key.non)


def test_voices_fails_on_missing_wav(voices_release: Path, tmp_path: Path) -> None:
    wav = (
        voices_release
        / "Speaker_Recognition/sid_eval/VOiCES_2019_Challenge_SID_eval_0004.wav"
    )
    wav.unlink()
    enrollment_output = tmp_path / "enrollment"
    VoicesChallengeDataPrep(
        voices_release, "eval", enrollment_output, partition="enrollment"
    ).prepare()
    assert (enrollment_output / ".done").is_file()

    output = tmp_path / "prepared"
    with pytest.raises(FileNotFoundError, match="VOiCES_2019_Challenge_SID_eval_0004"):
        VoicesChallengeDataPrep(voices_release, "eval", output).prepare()
    assert not (output / ".done").exists()


def test_voices_rejects_truncated_key(voices_release: Path, tmp_path: Path) -> None:
    key = (
        voices_release
        / "Development_Data/Speaker_Recognition/sid_dev_lists_and_keys/dev-trial-keys.lst"
    )
    key.write_text(key.read_text().splitlines()[0] + "\n")
    output = tmp_path / "prepared"
    with pytest.raises(ValueError, match="Different trial counts"):
        VoicesChallengeDataPrep(voices_release, "dev", output).prepare()
    assert not (output / ".done").exists()
