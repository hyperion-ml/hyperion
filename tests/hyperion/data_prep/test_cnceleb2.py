import shlex
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
from jsonargparse import ArgumentParser

from hyperion.data_prep import CNCeleb2DataPrep, DataPrep
from hyperion.io import RandomAccessAudioReader
from hyperion.utils import HyperDataset


@pytest.fixture
def cnceleb2_release(tmp_path: Path) -> Path:
    root = tmp_path / "CN-Celeb2 with 'quotes'"
    clips = {
        "id10000/vlog-01-10.flac": (517, 2000),
        "id10000/vlog-01-2.flac": (321, 1000),
        "id10000/vlog-02-001.flac": (480, 3000),
        "id10000/live_broadcast-01-001.flac": (640, 4000),
        "id10001/vlog-01-001.flac": (320, 5000),
        "id10002/interview-01-001.flac": (320, 6000),
    }
    for relative, (frames, value) in clips.items():
        path = root / "data" / relative
        path.parent.mkdir(exist_ok=True, parents=True)
        sf.write(path, np.full(frames, value, dtype=np.int16), 16000)
    (root / "spk.lst").write_text("id10001\nid10000\n")
    return root


def test_cnceleb2_cli() -> None:
    assert DataPrep.registry["cnceleb2"] is CNCeleb2DataPrep
    parser = ArgumentParser()
    CNCeleb2DataPrep.add_class_args(parser)
    required = ["--corpus-dir", "/input", "--output-dir", "/output"]
    assert not parser.parse_args(required).cat_sessions
    assert parser.parse_args([*required, "--cat-sessions"]).cat_sessions


@pytest.mark.parametrize("cat_sessions", [False, True])
def test_cnceleb2_training_bundle(
    cnceleb2_release: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cat_sessions: bool,
) -> None:
    monkeypatch.chdir(tmp_path)
    relative_output = Path("data") / "output with 'quotes'"
    output = tmp_path / relative_output
    CNCeleb2DataPrep(
        cnceleb2_release, output, cat_sessions, target_sample_freq=16000, num_threads=2
    ).prepare()
    dataset = HyperDataset.load(output, lazy=False)
    segments = dataset.segments()
    recordings = dataset.recordings()
    assert segments.df.index.equals(recordings.df.index)
    assert len(segments) == (4 if cat_sessions else 5)
    assert set(segments.df["speaker"]) == {"cnceleb-id10000", "cnceleb-id10001"}
    assert set(segments.df["genre"]) == {"live_broadcast", "vlog"}
    assert set(segments.df["session_id"]) == {"01", "02"}
    assert set(segments.df["corpusid"]) == {"cnceleb"}
    assert set(segments.df["dataset"]) == {"cnceleb2"}
    assert set(segments.df["original_bandwidth"]) == {8000}
    assert set(recordings.df["sample_freq"]) == {16000}
    assert set(recordings.df["target_sample_freq"]) == {16000}
    assert set(dataset.classes_value("speaker").df.index) == set(segments.df["speaker"])
    assert set(dataset.classes_value("genre").df.index) == set(segments.df["genre"])
    assert (output / "genre.csv").is_file()
    assert not dict(dataset.trials())
    assert not dict(dataset.enrollments())
    csv_segments = pd.read_csv(output / "segments.csv", dtype={"session_id": str})
    assert csv_segments.columns[0] == "id"
    assert set(csv_segments["session_id"]) == {"01", "02"}
    assert (output / ".done").is_file()

    key = "cnceleb-id10000-vlog-01"
    if not cat_sessions:
        assert set(recordings.df.index).issuperset({f"{key}-2", f"{key}-10"})
        assert recordings.df.loc[f"{key}-2", "storage_path"].endswith("vlog-01-2.flac")
        return

    assert recordings.df.loc["cnceleb-id10000-vlog-02", "storage_path"].endswith(
        "vlog-02-001.flac"
    )
    list_path = relative_output / "lists_cat" / f"{key}.ffconcat"
    command = shlex.split(recordings.df.loc[key, "storage_path"])
    assert command[command.index("-i") + 1] == str(list_path)
    entries = list_path.read_text().splitlines()
    assert entries[1].endswith("vlog-01-2.flac'")
    assert entries[2].endswith("vlog-01-10.flac'")
    assert recordings.df.loc[key, "duration"] == pytest.approx(838 / 16000)
    if shutil.which("ffmpeg") is not None:
        with RandomAccessAudioReader(
            recordings=recordings, segments=segments
        ) as reader:
            clips, rates = reader.read(key)
        assert rates == [16000]
        np.testing.assert_array_equal(
            clips[0], np.repeat([1000, 2000], [321, 517]) / 32768
        )


def test_cnceleb2_rejects_a_listed_speaker_without_audio(
    cnceleb2_release: Path, tmp_path: Path
) -> None:
    (cnceleb2_release / "spk.lst").write_text("id10000\nid19999\n")
    output = tmp_path / "invalid"
    with pytest.raises(ValueError, match="No CN-Celeb2 FLACs.*id19999"):
        CNCeleb2DataPrep(cnceleb2_release, output, cat_sessions=True).prepare()
    assert not (output / ".done").exists()
    assert not (output / "recordings.csv").exists()
