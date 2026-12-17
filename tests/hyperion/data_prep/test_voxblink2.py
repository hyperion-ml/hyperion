import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
from jsonargparse import ArgumentParser

from hyperion.data_prep import DataPrep, VoxBlink2DataPrep
from hyperion.io import RandomAccessAudioReader
from hyperion.utils import HyperDataset


@pytest.fixture
def voxblink2_corpus(tmp_path: Path) -> Path:
    """Create WAVs and raw Whisper rows with majority, tie, and missing votes."""
    root = tmp_path / "corpus with 'quotes'"
    resources = root / "resource"
    (resources / "data").mkdir(parents=True)
    (resources / "data" / "spk2videos").write_text(
        "id000002 single\nid000001 tie -video-with-hyphens missing empty plurality\n"
    )
    (resources / "asr_res").mkdir()
    (resources / "asr_res" / "id000001").write_text(
        "".join(
            f"id000001-{video}-{cut}\t{language}\tAutomatic transcript\t[]\n"
            for video, cut, language in (
                ("-video-with-hyphens", "10", "eng"),
                ("-video-with-hyphens", "2", "en"),
                ("-video-with-hyphens", "11", "fr"),
                ("-video-with-hyphens", "97", "fr"),
                ("-video-with-hyphens", "98", "fr"),
                ("tie", "00", "en"),
                ("tie", "01", "fr"),
                ("tie", "01", "fr"),
                ("tie", "02", "en"),
                ("tie", "02", "fr"),
                ("plurality", "00", "en"),
                ("plurality", "01", "en"),
                ("plurality", "02", "fr"),
                ("plurality", "03", "de"),
            )
        )
    )
    (root / "audio" / "id000001" / "empty").mkdir(parents=True)
    for speaker, video, cuts in (
        ("id000001", "-video-with-hyphens", ("11", "10", "2", "12")),
        ("id000001", "tie", ("00", "01", "02")),
        ("id000001", "plurality", ("00", "01", "02", "03")),
        ("id000002", "single", ("00000",)),
        ("id000002", "unlisted", ("00000",)),
    ):
        directory = root / "audio" / speaker / video
        directory.mkdir(parents=True)
        for cut in cuts:
            audio = np.full(320, 100 * int(cut), dtype=np.int16)
            sf.write(directory / f"{cut}.wav", audio, 16000)
    return root


def test_voxblink2_registration_and_cli() -> None:
    assert DataPrep.registry["voxblink2"] is VoxBlink2DataPrep
    parser = ArgumentParser()
    VoxBlink2DataPrep.add_class_args(parser)
    arguments = ["--corpus-dir", "/tmp/input", "--output-dir", "/tmp/output"]
    defaults = parser.parse_args(arguments)
    assert not defaults.cat_videos
    assert not defaults.merge_duplicated_speakers
    assert not defaults.remove_vb1_speakers
    explicit = parser.parse_args(
        [
            *arguments,
            "--cat-videos",
            "--merge-duplicated-speakers",
            "--remove-vb1-speakers",
        ]
    )
    assert explicit.cat_videos
    assert explicit.merge_duplicated_speakers
    assert explicit.remove_vb1_speakers


def test_voxblink2_utterance_layout_and_video_language(
    voxblink2_corpus: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    output = tmp_path / "utterances"
    VoxBlink2DataPrep(
        voxblink2_corpus, output, target_sample_freq=8000, num_threads=2
    ).prepare()
    dataset = HyperDataset.load(output, lazy=False)
    segments = dataset.segments().df
    recordings = dataset.recordings().df
    assert len(segments) == 12
    assert recordings.index.equals(segments.index)
    assert set(segments.speaker) == {"voxblink-id000001", "voxblink-id000002"}
    assert set(dataset.classes_value("speaker").df.index) == set(segments.speaker)
    assert set(dataset.classes_value("language_est").df.index) == {"eng"}
    assert set(recordings.sample_freq) == {16000}
    assert set(recordings.target_sample_freq) == {8000}
    assert set(segments.original_bandwidth) == {8000}
    assert set(segments.corpusid) == {"voxblink"}
    assert set(segments.dataset) == {"voxblink2"}
    assert all(segments.duration == 0.02)
    assert {"transcript", "language", "gender", "dialect"}.isdisjoint(segments)
    majority = segments[segments.video_id == "-video-with-hyphens"]
    assert set(majority.language_est) == {"eng"}
    assert set(majority.index) == {
        f"voxblink-id000001--video-with-hyphens-{cut}"
        for cut in ("2", "10", "11", "12")
    }
    assert (
        segments.loc[~segments.index.isin(majority.index), "language_est"].isna().all()
    )
    assert "Missing or empty audio for 2 listed VoxBlink2 videos" in caplog.text
    assert (output / ".done").is_file()


def test_voxblink2_concat_order_duration_and_language(
    voxblink2_corpus: Path, tmp_path: Path
) -> None:
    if shutil.which("ffmpeg") is None:
        pytest.skip("FFmpeg is required to read concatenated test audio")
    output = tmp_path / "output with 'quotes'"
    prep = VoxBlink2DataPrep(voxblink2_corpus, output, cat_videos=True)
    prep.prepare()
    prep.prepare()
    dataset = HyperDataset.load(output, lazy=False)
    segments = dataset.segments()
    recordings = dataset.recordings()
    assert len(segments) == 4
    key = "voxblink-id000001--video-with-hyphens"
    assert segments.df.loc[key, "language_est"] == "eng"
    assert segments.df.drop(key).language_est.isna().all()
    assert recordings.df.loc["voxblink-id000002-single", "storage_path"].endswith(
        "single/00000.wav"
    )
    assert (
        output / "lists_cat/voxblink-id000001/-video-with-hyphens.ffconcat"
    ).is_file()
    with RandomAccessAudioReader(recordings=recordings, segments=segments) as reader:
        clips, rates = reader.read(key)
    assert rates == [16000]
    np.testing.assert_allclose(
        clips[0], np.repeat([200, 1000, 1100, 1200], 320) / 32768
    )
    assert segments.df.loc[key, "duration"] == pytest.approx(len(clips[0]) / rates[0])


def test_voxblink2_unreadable_wav_does_not_publish(
    voxblink2_corpus: Path, tmp_path: Path
) -> None:
    broken = voxblink2_corpus / "audio/id000002/single/00000.wav"
    broken.write_bytes(b"invalid WAV")
    output = tmp_path / "invalid"
    with pytest.raises(ValueError, match="Could not inspect VoxBlink2 WAV"):
        VoxBlink2DataPrep(voxblink2_corpus, output, cat_videos=True).prepare()
    assert not (output / ".done").exists()
    assert not (output / "dataset.yaml").exists()
    assert not (output / "lists_cat").exists()


@pytest.mark.parametrize("cat_videos", [False, True])
def test_vb2_merges_speaker_labels_in_both_layouts(
    voxblink2_corpus: Path, tmp_path: Path, cat_videos: bool
) -> None:
    (voxblink2_corpus / "resource/vb2_confirmed_speaker_map.csv").write_text(
        "speaker,canonical_speaker\nvoxblink-id000002,voxblink-id000001\n"
    )
    output = tmp_path / "merged"
    VoxBlink2DataPrep(
        voxblink2_corpus, output, cat_videos=cat_videos, merge_duplicated_speakers=True
    ).prepare()
    dataset = HyperDataset.load(output, lazy=False)
    segments = dataset.segments().df
    assert set(segments["speaker"]) == {"voxblink-id000001"}
    assert list(dataset.classes_value("speaker").df.index) == ["voxblink-id000001"]
    alias_id = "voxblink-id000002-single" + ("" if cat_videos else "-00000")
    assert alias_id in segments.index
    assert (
        dataset.recordings()
        .df.loc[alias_id, "storage_path"]
        .endswith("id000002/single/00000.wav")
    )


@pytest.mark.parametrize(
    "merge,kept",
    [
        (False, {"voxblink-id000001", "voxblink-id000003"}),
        (True, {"voxblink-id000003"}),
    ],
)
def test_vb2_excludes_vb1_speakers_before_reading_audio(
    voxblink2_corpus: Path, tmp_path: Path, merge: bool, kept: set[str]
) -> None:
    resource = voxblink2_corpus / "resource"
    (resource / "vb2_confirmed_speaker_map.csv").write_text(
        "speaker,canonical_speaker\nvoxblink-id000002,voxblink-id000001\n"
    )
    (resource / "vb2_exclude_vb1_overlap.txt").write_text("voxblink-id000002\n")
    with (resource / "data/spk2videos").open("a") as stream:
        stream.write("id000003 other\n")
    path = voxblink2_corpus / "audio/id000003/other/00000.wav"
    path.parent.mkdir(parents=True)
    sf.write(path, np.zeros(320), 16000)
    (voxblink2_corpus / "audio/id000002/single/00000.wav").write_bytes(b"invalid WAV")

    output = tmp_path / "filtered"
    VoxBlink2DataPrep(
        voxblink2_corpus,
        output,
        merge_duplicated_speakers=merge,
        remove_vb1_speakers=True,
    ).prepare()
    dataset = HyperDataset.load(output, lazy=False)
    assert set(dataset.segments().df["speaker"]) == kept
    assert set(dataset.classes_value("speaker").df.index) == kept
    assert dataset.recordings().df.index.equals(dataset.segments().df.index)


def test_vb2_missing_optional_speaker_resources(
    voxblink2_corpus: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    output = tmp_path / "missing_metadata"
    VoxBlink2DataPrep(
        voxblink2_corpus,
        output,
        merge_duplicated_speakers=True,
        remove_vb1_speakers=True,
    ).prepare()
    assert len(HyperDataset.load(output).segments()) == 12
    assert "VoxBlink speaker map is missing" in caplog.text
    assert "VoxBlink speaker exclusion list is missing" in caplog.text
