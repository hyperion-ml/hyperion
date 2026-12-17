from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
from jsonargparse import ArgumentParser

from hyperion.data_prep import DataPrep, SITWDataPrep
from hyperion.io import RandomAccessAudioReader
from hyperion.utils import HyperDataset


@pytest.fixture
def sitw_release(tmp_path: Path) -> Path:
    """Create a small SITW release with overlapping lists and shared Assist audio."""
    root = tmp_path / "SITW"
    for subset in ("dev", "eval"):
        directory = root / subset
        for name in ("audio", "lists", "keys"):
            (directory / name).mkdir(parents=True)
        for filename in ("core", "query", "other", "multi"):
            sf.write(
                directory / f"audio/{filename}.flac",
                np.arange(1600, dtype=np.int16),
                16000,
            )

        (directory / "keys/meta.lst").write_text(
            "audio/core.flac ABCD f studio 123 4 4.1 1 clean 0 interview\n"
            "audio/query.flac ABCD f studio 456 8 8.1 1 clean 0 interview\n"
            "audio/other.flac WXYZ m podium 789 3 3.1 1 noise 1 panel\n"
            "audio/multi.flac ABCD f studio 123 0 0.1 2+ noise 1 interview "
            "background speech, crowd cheering\n"
        )
        (directory / "lists/enroll-core.lst").write_text("06866 audio/core.flac\n")
        (directory / "lists/enroll-assist.lst").write_text(
            "00001 audio/multi.flac 0.02 0.05\n00002 audio/multi.flac 0.06 0.08\n"
        )
        (directory / "lists/test-core.lst").write_text(
            "audio/query.flac\naudio/other.flac\n"
        )
        (directory / "lists/test-multi.lst").write_text(
            "audio/core.flac\naudio/query.flac\naudio/other.flac\naudio/multi.flac\n"
        )
        for enroll, models in (("core", ["06866"]), ("assist", ["00001", "00002"])):
            for test, positive in (("core", "query"), ("multi", "multi")):
                condition = f"{enroll}-{test}"
                rows = [
                    (model, f"audio/{clip}.flac", label)
                    for model in models
                    for clip, label in ((positive, "tgt"), ("other", "imp"))
                ]
                (directory / f"keys/{condition}.lst").write_text(
                    "".join(f"{model} {clip} {label}\n" for model, clip, label in rows)
                )
                (directory / f"lists/trial-{condition}.lst").write_text(
                    "".join(f"{model} {clip}\n" for model, clip, _ in rows)
                )
    return root


def test_sitw_cli() -> None:
    assert DataPrep.registry["sitw"] is SITWDataPrep
    parser = ArgumentParser()
    SITWDataPrep.add_class_args(parser)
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
            "enroll-assist",
        ]
    )
    assert args.partition == "enroll-assist"


@pytest.mark.parametrize("subset,use_kaldi_ids", [("dev", False), ("eval", True)])
def test_sitw_saves_all_conditions_and_assist_windows(
    sitw_release: Path, tmp_path: Path, subset: str, use_kaldi_ids: bool
) -> None:
    output = tmp_path / "prepared"
    SITWDataPrep(
        sitw_release, subset, output, use_kaldi_ids=use_kaldi_ids, num_threads=2
    ).prepare()
    assert pd.read_csv(output / "segments.csv", nrows=0).columns[0] == "id"
    dataset = HyperDataset.load(output, lazy=False)
    segments = dataset.segments()
    recordings = dataset.recordings()
    prefix = "sitw-ABCD-" if use_kaldi_ids else ""
    assert len(recordings) == 4
    assert len(segments) == 6
    assert len((output / "segments.csv").read_text().splitlines()) == len(segments) + 1
    assert set(segments.df["subset"]) == {subset}
    assert set(segments.df["original_bandwidth"]) == {8000}
    assert set(dataset.classes_value("speaker").df.index) == {"sitw-ABCD", "sitw-WXYZ"}
    assert pd.isna(segments.df.loc[f"{prefix}multi", "speaker"])
    assert segments.df.loc[f"{prefix}multi", "poi"] == "sitw-ABCD"

    core = dataset.enrollments_value("enroll_core").df
    assist = dataset.enrollments_value("enroll_assist").df
    assert core.loc["06866", "segmentid"] == f"{prefix}core"
    assert list(assist.index) == ["00001", "00002"]
    assert assist["segmentid"].tolist() == [
        f"{prefix}multi-assist-00001",
        f"{prefix}multi-assist-00002",
    ]
    window = segments.df.loc[assist.loc["00001", "segmentid"]]
    assert window["recording"] == f"{prefix}multi"
    assert window["speaker"] == "sitw-ABCD"
    assert window["start"] == pytest.approx(0.02)
    assert window["duration"] == pytest.approx(0.03)
    assert window["session_start"] == 0
    assert window["session_notes"] == "background speech, crowd cheering"

    assert set(dict(dataset.trials())) == {
        "core-core",
        "core-multi",
        "assist-core",
        "assist-multi",
    }
    for name, key in dataset.trials():
        models = assist.index if name.startswith("assist") else core.index
        positive = "multi" if name.endswith("multi") else "query"
        assert set(key.model_set) == set(models)
        assert key.tar[:, list(key.seg_set).index(f"{prefix}{positive}")].all()
        assert key.tar.sum() == key.non.sum() == len(models)

    with RandomAccessAudioReader(recordings=recordings, segments=segments) as reader:
        waves, rates = reader.read([f"{prefix}multi", window["id"]])
    assert rates == [16000, 16000]
    np.testing.assert_array_equal(waves[1], waves[0][320:800])
    assert (output / ".done").is_file()


@pytest.mark.parametrize("subset,use_kaldi_ids", [("dev", False), ("eval", True)])
def test_sitw_partition_bundles(
    sitw_release: Path, tmp_path: Path, subset: str, use_kaldi_ids: bool
) -> None:
    partitions = {
        "enroll-core": {"core"},
        "enroll-assist": {"multi-assist-00001", "multi-assist-00002"},
        "test-core": {"query", "other"},
        "test-multi": {"core", "query", "other", "multi"},
    }
    enrollment_models = {}
    for partition, expected in partitions.items():
        output = tmp_path / partition
        SITWDataPrep(
            sitw_release,
            subset,
            output,
            use_kaldi_ids=use_kaldi_ids,
            partition=partition,
        ).prepare()
        dataset = HyperDataset.load(output, lazy=False)
        segments = dataset.segments().df
        assert segments.columns[0] == "id"
        assert set(segments["partition"]) == {partition}
        assert set(segments.recording) == set(dataset.recordings().df.index)
        if use_kaldi_ids:
            expected = {
                f"sitw-{'WXYZ' if clip == 'other' else 'ABCD'}-{clip}"
                for clip in expected
            }
        assert set(segments.index) == expected

        role, condition = partition.split("-")
        if role == "enroll":
            assert not dict(dataset.trials())
            enrollments = dict(dataset.enrollments())
            assert set(enrollments) == {f"enroll_{condition}"}
            enrollment = enrollments[f"enroll_{condition}"].df
            assert set(enrollment.segmentid) == expected
            enrollment_models[condition] = set(enrollment.index)
        else:
            assert not dict(dataset.enrollments())
            keys = dict(dataset.trials())
            assert set(keys) == {f"core-{condition}", f"assist-{condition}"}
            for name, key in keys.items():
                assert set(key.model_set) == enrollment_models[name.split("-")[0]]
                assert set(key.seg_set) <= expected
                assert key.tar.sum() == key.non.sum() == len(key.model_set)


def test_sitw_rejects_assist_window_past_audio(
    sitw_release: Path, tmp_path: Path
) -> None:
    enroll = sitw_release / "eval/lists/enroll-assist.lst"
    enroll.write_text("00001 audio/multi.flac 0.02 8.2\n")
    output = tmp_path / "invalid"
    with pytest.raises(ValueError, match="Invalid SITW Assist windows"):
        SITWDataPrep(sitw_release, "eval", output).prepare()
    assert not (output / ".done").exists()


def test_sitw_rejects_incomplete_trial_key(sitw_release: Path, tmp_path: Path) -> None:
    key = sitw_release / "dev/keys/core-core.lst"
    key.write_text("06866 audio/query.flac tgt\n")
    output = tmp_path / "incomplete"
    with pytest.raises(ValueError, match="Different trial counts"):
        SITWDataPrep(sitw_release, "dev", output).prepare()
    assert not (output / ".done").exists()
