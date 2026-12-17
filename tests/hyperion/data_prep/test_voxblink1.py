import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
import yaml
from jsonargparse import ArgumentParser

from hyperion.data_prep import DataPrep, VoxBlink1DataPrep
from hyperion.io import RandomAccessAudioReader
from hyperion.utils import EnrollmentMap, HyperDataset, ProbeKey


@pytest.fixture
def voxblink1_corpus(tmp_path: Path) -> Path:
    """Create overlapping lists with hyphenated video IDs and partial metadata."""
    root = tmp_path / "corpus with 'quotes'"
    data = root / "resource" / "data"
    data.mkdir(parents=True)
    meta = root / "resource" / "meta"
    meta.mkdir()
    clean = [
        "id00001--JJIWq46OXA-00002",
        "id00001--JJIWq46OXA-00000",
        "id00002--JJIWq46OXA-00000",
        "id00003-video-missing-00000",
    ]
    (data / "utt_clean.txt").write_text("\n".join(clean) + "\n")
    (data / "utt_full.txt").write_text(
        "\n".join([*clean, "id00001--JJIWq46OXA-00001"]) + "\n"
    )
    (meta / "spk2gender").write_text("id00001 Female\n")
    (meta / "spk2lan").write_text("id00001 english 3\nid00002 haitian-creole 1\n")
    (meta / "spk2loc").write_text("id00001 U.S.\nid00002 U.K.\nid00002 Pakistan\n")
    (meta / "utt2dur").write_text("id00001--JJIWq46OXA-00000 9.99\n")
    for speaker, utterance, value in (
        ("id00001", "00000", 1000),
        ("id00001", "00001", 2000),
        ("id00001", "00002", 3000),
        ("id00002", "00000", 4000),
    ):
        path = root / "audio" / speaker / "-JJIWq46OXA" / f"{utterance}.wav"
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(path, np.full(320, value, dtype=np.int16), 16000)
    return root


def test_cli_defaults_and_registration() -> None:
    assert DataPrep.registry["voxblink1"] is VoxBlink1DataPrep
    parser = ArgumentParser()
    VoxBlink1DataPrep.add_class_args(parser)
    required = ["--corpus-dir", "/tmp/in", "--output-dir", "/tmp/out"]
    defaults = parser.parse_args(required)
    assert defaults.subset == "clean"
    assert not defaults.cat_videos
    assert not defaults.merge_duplicated_speakers
    explicit = parser.parse_args(
        [*required, "--subset", "full", "--cat-videos", "--merge-duplicated-speakers"]
    )
    assert explicit.subset == "full"
    assert explicit.cat_videos
    assert explicit.merge_duplicated_speakers


def test_utterance_lists_and_metadata(
    voxblink1_corpus: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    clean_dir = tmp_path / "clean"
    full_dir = tmp_path / "full"
    VoxBlink1DataPrep(
        voxblink1_corpus, clean_dir, target_sample_freq=8000, num_threads=2
    ).prepare()
    VoxBlink1DataPrep(
        voxblink1_corpus, full_dir, subset="full", use_kaldi_ids=True
    ).prepare()
    clean = HyperDataset.load(clean_dir, lazy=False)
    full = HyperDataset.load(full_dir, lazy=False)
    segments = clean.segments().df
    recordings = clean.recordings().df
    speakers = clean.classes_value("speaker").df
    assert segments.index.tolist() == [
        "voxblink-id00001--JJIWq46OXA-00000",
        "voxblink-id00001--JJIWq46OXA-00002",
        "voxblink-id00002--JJIWq46OXA-00000",
    ]
    assert set(full.segments().df.index) - set(segments.index) == {
        "voxblink-id00001--JJIWq46OXA-00001"
    }
    assert recordings.index.equals(segments.index)
    assert recordings["duration"].tolist() == pytest.approx([0.02] * 3)
    assert set(recordings["sample_freq"]) == {16000}
    assert set(recordings["target_sample_freq"]) == {8000}
    assert set(segments["original_bandwidth"]) == {8000}
    assert set(segments["video_id"]) == {"-JJIWq46OXA"}
    assert set(segments["corpusid"]) == {"voxblink"}
    assert set(segments["dataset"]) == {"voxblink1"}
    assert set(segments["speaker"]) == set(speakers.index)
    assert segments["language_est"].tolist() == ["eng", "eng", "hat"]
    assert speakers.loc["voxblink-id00001", "language_est"] == "eng"
    assert set(clean.classes_value("language_est").df.index) == {"eng", "hat"}
    assert "language" not in segments
    assert "language" not in clean.classes_keys()
    assert segments["gender"].dropna().tolist() == ["f", "f"]
    assert "dialect" not in segments
    assert speakers.loc["voxblink-id00001", "speaker_country"] == "usa"
    assert pd.isna(speakers.loc["voxblink-id00002", "speaker_country"])
    assert "Missing 1 VoxBlink1 clean WAVs" in caplog.text
    assert "Conflicting VoxBlink1 spk2loc" in caplog.text
    assert (clean_dir / ".done").is_file()


@pytest.mark.parametrize(
    "subset,values", [("clean", [1000, 3000]), ("full", [1000, 2000, 3000])]
)
def test_video_concatenation(
    voxblink1_corpus: Path, tmp_path: Path, subset: str, values: list[int]
) -> None:
    if shutil.which("ffmpeg") is None:
        pytest.skip("FFmpeg is required to read VoxBlink1 concatenations")
    output = tmp_path / "output with 'quotes'"
    VoxBlink1DataPrep(
        voxblink1_corpus, output, subset=subset, cat_videos=True
    ).prepare()
    dataset = HyperDataset.load(output, lazy=False)
    segments = dataset.segments()
    recordings = dataset.recordings()
    assert segments.df.index.tolist() == [
        "voxblink-id00001--JJIWq46OXA",
        "voxblink-id00002--JJIWq46OXA",
    ]
    with RandomAccessAudioReader(recordings=recordings, segments=segments) as reader:
        clips, rates = reader.read(segments.df.index.tolist())
    assert rates == [16000, 16000]
    np.testing.assert_allclose(clips[0], np.repeat(values, 320) / 32768)
    np.testing.assert_allclose(clips[1], np.full(320, 4000 / 32768))
    assert recordings.df["duration"].tolist() == pytest.approx(
        [len(clip) / rate for clip, rate in zip(clips, rates)]
    )


def test_missing_audio_leaves_no_completion_marker(
    voxblink1_corpus: Path, tmp_path: Path
) -> None:
    data = voxblink1_corpus / "resource" / "data"
    (data / "utt_clean.txt").write_text("id00003-video-missing-00000\n")
    output = tmp_path / "output"
    prep = VoxBlink1DataPrep(voxblink1_corpus, output)
    done = output / ".done"
    done.touch()
    with pytest.raises(ValueError, match="No usable VoxBlink1 clean WAVs"):
        prep.prepare()
    assert not done.exists()


@pytest.fixture
def voxblink1_ossi(voxblink1_corpus: Path) -> Path:
    """Add small fixture lists for each of the nine official directory layouts."""
    root = voxblink1_corpus
    data = root / "resource" / "data"
    gallery_ids = ["id00001--JJIWq46OXA-00000"]
    for index in (3, 4, 5, 6):
        utterance = f"{index:05d}"
        path = root / "audio" / "id00001" / "-JJIWq46OXA" / f"{utterance}.wav"
        sf.write(path, np.zeros(320, dtype=np.int16), 16000)
        gallery_ids.append(f"id00001--JJIWq46OXA-{utterance}")
    with (data / "utt_clean.txt").open("a") as stream:
        stream.writelines(f"{utt}\n" for utt in gallery_ids[1:])
    for folder in ("Small_120", "Medium_1.2k", "Large_12k"):
        for count in (1, 3, 5):
            condition = data / "ossi" / folder / f"perspk{count}"
            condition.mkdir(parents=True)
            (condition / "gallery").write_text(
                "".join(f"{utt} 0\n" for utt in gallery_ids[:count])
            )
            (condition / "probe").write_text(
                "id00001--JJIWq46OXA-00002 0\nid00002--JJIWq46OXA-00000 1\n"
            )
    return root


def test_exports_all_ossi_conditions(voxblink1_ossi: Path, tmp_path: Path) -> None:
    output = tmp_path / "clean_ossi"
    VoxBlink1DataPrep(voxblink1_ossi, output, use_kaldi_ids=True).prepare()
    dataset = HyperDataset.load(output, lazy=False)
    manifest = yaml.safe_load((output / "dataset.yaml").read_text())
    assert len(dict(dataset.enrollments())) == len(dict(dataset.probes())) == 9
    for size, source_folder in (
        ("small", "Small_120"),
        ("medium", "Medium_1.2k"),
        ("large", "Large_12k"),
    ):
        for count in (1, 3, 5):
            gallery_name = f"gallery_ossi_{size}_perspk{count}"
            probe_name = f"probes_ossi_{size}_perspk{count}"
            model_id = f"{source_folder}-perspk{count}-0"
            gallery = dataset.enrollments_value(gallery_name)
            probes = dataset.probes_value(probe_name)
            assert isinstance(gallery, EnrollmentMap)
            assert isinstance(probes, ProbeKey)
            assert gallery.df.index.tolist() == [model_id] * count
            assert set(gallery.df["segmentid"]).issubset(dataset.segments().df.index)
            assert manifest["enrollments"][gallery_name] == f"{gallery_name}.csv"
            assert manifest["probes"][probe_name] == f"{probe_name}.csv"
            assert (output / f"{probe_name}.csv").read_text().splitlines() == [
                "modelid,segmentid",
                f"{model_id},voxblink-id00001--JJIWq46OXA-00002",
                ",voxblink-id00002--JJIWq46OXA-00000",
            ]
            assert pd.isna(
                probes.df.loc["voxblink-id00002--JJIWq46OXA-00000", "modelid"]
            )


def test_vb1_merges_labels_and_preserves_ossi(
    voxblink1_ossi: Path, tmp_path: Path
) -> None:
    path = voxblink1_ossi / "resource/vb1_confirmed_speaker_map.csv"
    path.write_text("speaker,canonical_speaker\nvoxblink-id00002,voxblink-id00001\n")
    output = tmp_path / "merged"
    VoxBlink1DataPrep(voxblink1_ossi, output, merge_duplicated_speakers=True).prepare()
    dataset = HyperDataset.load(output, lazy=False)
    segments = dataset.segments().df
    assert set(segments["speaker"]) == {"voxblink-id00001"}
    assert list(dataset.classes_value("speaker").df.index) == ["voxblink-id00001"]
    alias_segment = "voxblink-id00002--JJIWq46OXA-00000"
    assert alias_segment in dataset.recordings().df.index
    assert segments.loc[alias_segment, "language_est"] == "hat"
    assert set(dataset.classes_value("language_est").df.index) == {"eng", "hat"}
    assert len(list(dataset.probes())) == 9
    key = dataset.probes_value("probes_ossi_small_perspk1")
    assert pd.isna(key.df.loc[alias_segment, "modelid"])


@pytest.mark.parametrize("subset,cat_videos", [("full", False), ("clean", True)])
def test_ossi_export_only_for_clean_utterances(
    voxblink1_corpus: Path, tmp_path: Path, subset: str, cat_videos: bool
) -> None:
    (voxblink1_corpus / "resource" / "data" / "ossi").mkdir()
    output = tmp_path / "output"
    VoxBlink1DataPrep(
        voxblink1_corpus, output, subset=subset, cat_videos=cat_videos
    ).prepare()
    dataset = HyperDataset.load(output)
    assert not list(dataset.enrollments())
    assert not list(dataset.probes())


@pytest.mark.parametrize(
    "contents,exception,message",
    [
        (None, FileNotFoundError, "probe"),
        (
            "id00003-video-missing-00000 1\n",
            ValueError,
            "1 unavailable VoxBlink1 OSSI segments",
        ),
        (
            "id00002--JJIWq46OXA-00000 0\n",
            ValueError,
            "Inconsistent VoxBlink1 OSSI probe labels",
        ),
    ],
)
def test_ossi_export_fails_before_saving_invalid_protocol(
    voxblink1_ossi: Path,
    tmp_path: Path,
    contents: str | None,
    exception: type[Exception],
    message: str,
) -> None:
    probe = voxblink1_ossi / "resource/data/ossi/Large_12k/perspk5/probe"
    if contents is None:
        probe.unlink()
    else:
        probe.write_text(contents)
    output = tmp_path / "output"
    with pytest.raises(exception, match=message):
        VoxBlink1DataPrep(voxblink1_ossi, output).prepare()
    assert not (output / ".done").exists()
    assert not list(output.glob("gallery_ossi_*.csv"))
