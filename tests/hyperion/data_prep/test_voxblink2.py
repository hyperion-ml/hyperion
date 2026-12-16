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
    assert not parser.parse_args(arguments).cat_videos
    assert parser.parse_args([*arguments, "--cat-videos"]).cat_videos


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
    assert set(segments.speaker) == {"voxblink2-id000001", "voxblink2-id000002"}
    assert set(dataset.classes_value("speaker").df.index) == set(segments.speaker)
    assert set(dataset.classes_value("language_est").df.index) == {"eng"}
    assert set(recordings.sample_freq) == {16000}
    assert set(recordings.target_sample_freq) == {8000}
    assert set(segments.original_bandwidth) == {8000}
    assert all(segments.duration == 0.02)
    assert {"transcript", "language", "gender", "dialect"}.isdisjoint(segments)
    majority = segments[segments.video_id == "-video-with-hyphens"]
    assert set(majority.language_est) == {"eng"}
    assert set(majority.index) == {
        f"voxblink2-id000001--video-with-hyphens-{cut}"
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
    key = "voxblink2-id000001--video-with-hyphens"
    assert segments.df.loc[key, "language_est"] == "eng"
    assert segments.df.drop(key).language_est.isna().all()
    assert recordings.df.loc["voxblink2-id000002-single", "storage_path"].endswith(
        "single/00000.wav"
    )
    assert (
        output / "lists_cat/voxblink2-id000001/-video-with-hyphens.ffconcat"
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
