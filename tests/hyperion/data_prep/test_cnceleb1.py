from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from jsonargparse import ArgumentParser

from hyperion.data_prep import CNCeleb1DataPrep, DataPrep
from hyperion.utils import HyperDataset


@pytest.fixture
def cnceleb1_release(tmp_path: Path) -> Path:
    root = tmp_path / "CN-Celeb_flac"
    (root / "dev").mkdir(parents=True)
    (root / "dev/dev.lst").write_text("id00000\n")
    lists = root / "eval/lists"
    lists.mkdir(parents=True)
    (lists / "enroll.lst").write_text(
        "id00800-enroll enroll/id00800-enroll.wav\n"
        "id00801-enroll enroll/id00801-enroll.wav\n"
    )
    (lists / "enroll.map").write_text(
        "id00800-enroll id00800/speech-01-001.wav id00800/speech-01-002.wav\n"
        "id00801-enroll id00801/live_broadcast-01-001.wav id00801/vlog-01-001.wav\n"
    )
    (lists / "test.lst").write_text(
        "test/id00800-vlog-01-001.wav\ntest/id00801-speech-03-001.wav\n"
    )
    (lists / "trials.lst").write_text(
        "id00800-enroll test/id00800-vlog-01-001.wav 1\n"
        "id00801-enroll test/id00800-vlog-01-001.wav 0\n"
        "id00801-enroll test/id00801-speech-03-001.wav 1\n"
    )
    for relative in (
        "data/id00000/vlog-01-002.flac",
        "data/id00000/vlog-01-010.flac",
        "data/id00800/speech-01-001.flac",
        "eval/enroll/id00800-enroll.flac",
        "eval/enroll/id00801-enroll.flac",
        "eval/test/id00800-vlog-01-001.flac",
        "eval/test/id00801-speech-03-001.flac",
    ):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(path, np.zeros(320, dtype=np.int16), 16000)
    return root


def test_cnceleb1_cli() -> None:
    assert DataPrep.registry["cnceleb1"] is CNCeleb1DataPrep
    parser = ArgumentParser()
    CNCeleb1DataPrep.add_class_args(parser)
    args = parser.parse_args(
        [
            "--corpus-dir",
            "/input",
            "--output-dir",
            "/output",
            "--subset",
            "eval",
            "--partition",
            "test",
        ]
    )
    assert args.subset == "eval"
    assert args.partition == "test"


@pytest.mark.parametrize("cat_sessions", [False, True])
def test_cnceleb1_dev(
    cnceleb1_release: Path, tmp_path: Path, cat_sessions: bool
) -> None:
    output = tmp_path / "dev"
    CNCeleb1DataPrep(
        cnceleb1_release, output, "dev", cat_sessions=cat_sessions
    ).prepare()
    dataset = HyperDataset.load(output, lazy=False)
    key = "cnceleb-id00000-vlog-01"
    ids = [key] if cat_sessions else [f"{key}-002", f"{key}-010"]
    assert dataset.segments().df.index.tolist() == ids
    assert dataset.recordings().df.index.tolist() == ids
    assert set(dataset.segments().df["dataset"]) == {"cnceleb1"}
    assert dataset.classes_value("speaker").df.index.tolist() == ["cnceleb-id00000"]
    assert dataset.classes_value("genre").df.index.tolist() == ["vlog"]
    assert not dict(dataset.trials())
    assert not dict(dataset.enrollments())


def test_cnceleb1_eval(cnceleb1_release: Path, tmp_path: Path) -> None:
    enroll_output = tmp_path / "enroll"
    test_output = tmp_path / "test"
    for partition, output in (("enrollment", enroll_output), ("test", test_output)):
        CNCeleb1DataPrep(
            cnceleb1_release, output, "eval", partition=partition
        ).prepare()
        assert (output / "segments.csv").read_text().startswith("id,")
    enrollment = HyperDataset.load(enroll_output, lazy=False)
    test = HyperDataset.load(test_output, lazy=False)
    mapping = enrollment.enrollments_value("enrollment").df
    segments = enrollment.segments().df
    key = test.trials_value("trials")
    assert not dict(enrollment.trials())
    assert not dict(test.enrollments())
    assert mapping.index.tolist() == ["id00800-enroll", "id00801-enroll"]
    assert set(mapping["segmentid"]) == set(segments.index)
    assert segments.loc["cnceleb-id00800-enroll", "genre"] == "speech"
    assert segments.loc["cnceleb-id00800-enroll", "session_id"] == "01"
    assert segments["genre"].isna().sum() == 1
    assert segments["session_id"].isna().sum() == 1
    assert enrollment.classes_value("genre").df.index.tolist() == ["speech"]
    assert test.classes_value("genre").df.index.tolist() == ["speech", "vlog"]
    assert test.segments().df["session_id"].tolist() == ["01", "03"]
    assert list(key.model_set) == mapping.index.tolist()
    assert list(key.seg_set) == test.segments().df.index.tolist()
    np.testing.assert_array_equal(key.tar, [[True, False], [False, True]])
    np.testing.assert_array_equal(key.non, [[False, False], [True, False]])
    for dataset in (enrollment, test):
        assert all(
            Path(path).is_file() for path in dataset.recordings().df.storage_path
        )


def test_cnceleb1_rejects_unknown_trial_model(
    cnceleb1_release: Path, tmp_path: Path
) -> None:
    path = cnceleb1_release / "eval/lists/trials.lst"
    path.write_text("id00899-enroll test/id00800-vlog-01-001.wav 0\n")
    output = tmp_path / "invalid"
    with pytest.raises(ValueError, match="Unknown CN-Celeb1 trial reference"):
        CNCeleb1DataPrep(cnceleb1_release, output, "eval", partition="test").prepare()
    assert not (output / ".done").exists()
