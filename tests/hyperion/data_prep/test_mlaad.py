"""Tests for the MLAAD data preparation class."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
from jsonargparse import ArgumentParser

from hyperion.bin.prepare_data import DataPrep
from hyperion.data_prep import MLAADDataPrep
from hyperion.utils import HyperDataset

SOURCE_UTTERANCE = "en_US/by_book/female/sample_speaker/sample_book/wavs/sample_01.wav"


def _write_wav(path: Path, sample_rate: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.zeros(sample_rate // 10, dtype=np.float32), sample_rate)


def _write_metadata(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "path",
        "original_file",
        "language",
        "is_original_language",
        "duration",
        "training_data",
        "model_name",
        "architecture",
        "transcript",
    ]
    if any("reference_speaker" in row for row in rows):
        columns.append("reference_speaker")
    with path.open("w", encoding="utf-8", newline="") as stream:
        stream.write("|".join(columns) + "\n")
        for row in rows:
            stream.write("|".join(row.get(column, "") for column in columns) + "\n")


@pytest.fixture
def mlaad_corpus(tmp_path: Path) -> Path:
    root = tmp_path / "MLAAD"
    tts_path = root / "fake" / "pt" / "example_tts" / "pt_sample.wav"
    griffin_path = root / "fake" / "en" / "griffin_lim" / "en_sample.wav"
    _write_wav(tts_path, sample_rate=16000)
    _write_wav(griffin_path, sample_rate=22050)
    _write_metadata(
        root / "fake" / "pt" / "example_tts" / "meta.csv",
        [
            {
                "path": "./fake/pt/example_tts/pt_sample.wav",
                "original_file": SOURCE_UTTERANCE,
                "language": "pt",
                "is_original_language": "False",
                "duration": "0.100",
                "training_data": "multi-dataset",
                "model_name": "example/tts",
                "architecture": "VITS",
                "transcript": 'Olá, "mundo"!',
            }
        ],
    )
    _write_metadata(
        root / "fake" / "en" / "griffin_lim" / "meta.csv",
        [
            {
                "path": "./fake/en/griffin_lim/en_sample.wav",
                "original_file": SOURCE_UTTERANCE,
                "language": "en",
                "is_original_language": "True",
                "duration": "0.100",
                "training_data": "none",
                "model_name": "griffin_lim",
                "architecture": "griffin_lim",
                "transcript": "A source transcript.",
            }
        ],
    )
    return root


def _prepare(root: Path, output: Path, **kwargs) -> HyperDataset:
    prep = MLAADDataPrep(root, output, num_threads=1, **kwargs)
    prep.prepare()
    return HyperDataset.load(output, lazy=False)


def test_mlaad_registers_and_parses_cli_arguments() -> None:
    assert DataPrep.registry["mlaad"] is MLAADDataPrep
    parser = ArgumentParser()
    MLAADDataPrep.add_class_args(parser)
    args = parser.parse_args(
        [
            "--corpus-dir",
            "/tmp/in",
            "--output-dir",
            "/tmp/out",
            "--languages",
            "pt",
            "--components",
            "tts",
            "--split-strategy",
            "source_utterance",
            "--subset",
            "dev",
        ]
    )
    assert args.languages == ["pt"]
    assert args.components == ["tts"]
    assert args.subset == "dev"


def test_mlaad_saves_labels_metadata_and_native_bandwidth(
    mlaad_corpus: Path, tmp_path: Path
) -> None:
    dataset = _prepare(mlaad_corpus, tmp_path / "prepared", target_sample_freq=8000)
    segments = dataset.segments().df
    recordings = dataset.recordings().df

    assert len(segments) == len(recordings) == 2
    assert set(segments.dataset) == set(segments.corpusid) == {"mlaad"}
    assert set(segments.original_spoof_det) == {"spoof"}
    assert "dataset_spoof_det" not in segments
    assert "model_name" not in segments
    assert set(segments.subset) == {"unsplit"}
    assert (tmp_path / "prepared" / ".done").is_file()

    tts = segments.loc[segments.component == "tts"].iloc[0]
    reconstruction = segments.loc[segments.component == "griffin_lim"].iloc[0]
    assert tts.spoof_det == "spoof"
    assert tts.spoof_method == "TTS"
    assert tts.spoof_access == "LA"
    assert tts.deepfake_model == "example/tts"
    assert tts.speaker is pd.NA or pd.isna(tts.speaker)
    assert tts.language == "por"
    assert tts.is_original_language == False  # noqa: E712
    assert tts.transcript == 'Olá, "mundo"!'
    assert tts.source_utterance_id == SOURCE_UTTERANCE
    assert tts.vocoder_resynth == "N"
    assert pd.isna(tts.vocoder)
    assert tts.vocoder_used == "Y"
    assert tts.neural_codec_used == "N"

    assert reconstruction.spoof_det == "bonafide"
    assert pd.isna(reconstruction.spoof_method)
    assert pd.isna(reconstruction.spoof_access)
    assert reconstruction.vocoder_resynth == "Y"
    assert reconstruction.vocoder == "Griffin-Lim"
    assert reconstruction.vocoder_used == "Y"
    assert reconstruction.neural_codec_used == "N"
    assert pd.isna(reconstruction.acoustic_system)
    assert pd.isna(reconstruction.deepfake_model)
    assert reconstruction.speaker == "mailabs-en_us-f-sample_speaker"
    assert reconstruction.gender == "f"

    assert recordings.loc[tts.name, "sample_freq"] == 16000
    assert recordings.loc[reconstruction.name, "sample_freq"] == 22050
    assert recordings.loc[tts.name, "target_sample_freq"] == 8000
    assert tts.original_bandwidth == 8000
    assert reconstruction.original_bandwidth == 11025
    assert dict(dataset.trials()) == {}
    assert set(dataset.classes_keys()) >= {
        "spoof_det",
        "original_spoof_det",
        "language",
        "vocoder_resynth",
    }


def test_mlaad_filters_keep_stable_ids(mlaad_corpus: Path, tmp_path: Path) -> None:
    all_data = _prepare(mlaad_corpus, tmp_path / "all")
    tts_data = _prepare(
        mlaad_corpus,
        tmp_path / "tts",
        languages=["pt"],
        systems=["example_tts"],
        components=["tts"],
    )
    all_segments = all_data.segments().df
    tts_segments = tts_data.segments().df
    expected_id = all_segments.index[all_segments.component == "tts"].item()
    assert tts_segments.index.tolist() == [expected_id]


@pytest.mark.parametrize(
    "source, expected",
    [
        ("GradTTS", "Grad-TTS"),
        ("Grad-TTS", "Grad-TTS"),
        ("fast_pitch", "FastPitch"),
        ("glow-tts", "Glow-TTS"),
        ("tacotron2-DCA", "Tacotron2"),
        ("tacotron2-DDC", "Tacotron2"),
        ("tacotron2-DDC-GST", "Tacotron2"),
        ("tacotron2-DDC_ph", "Tacotron2"),
        ("tacotron-DDC", "Tacotron"),
        ("vits", "VITS"),
        ("vits-female", "VITS"),
        ("vits-male", "VITS"),
        ("vits-neon", "VITS"),
        ("vits--neon", "VITS"),
        ("bark", "Bark"),
        ("suno/bark", "Bark"),
        ("suno/bark-small", "Bark"),
        ("facebook/mms-tts-deu", "MMS-TTS"),
        ("facebook/mms-tts-eng", "MMS-TTS"),
        ("microsoft/speecht5_tts", "SpeechT5"),
        ("e2-tts", "E2-TTS"),
        ("f5-tts", "F5-TTS"),
        ("neural_hmm", "NeuralHMM"),
        ("speedy-speech", "SpeedySpeech"),
        ("optispeech", "OptiSpeech"),
        ("overflow", "Overflow"),
        ("kokoro", "Kokoro"),
        ("jenny", "Jenny"),
        ("parler_tts_large_v1", "Parler-TTS"),
        ("parler_tts_mini_v0.1", "Parler-TTS"),
        ("parler_tts_mini_v1", "Parler-TTS"),
        ("Llasa-1B", "Llasa"),
        ("Llasa-1B-Multilingual", "Llasa"),
        ("Llasa-3B", "Llasa"),
        ("Llasa-8B", "Llasa"),
        ("Spark-TTS-0.5B", "Spark-TTS"),
        ("tortoise-v2", "Tortoise"),
        ("zonosTTS-v0.1", "ZonosTTS"),
        ("orpheus-tts-0.1-finetune", "Orpheus-TTS"),
        ("capacitron-t2-c50", "Capacitron"),
        ("xtts_v1.1", "XTTS-v1"),
        ("xtts_v2", "XTTS-v2"),
        ("Resemble.ai (April 12th, 2025)", "Resemble.ai (April 12th, 2025)"),
        ("unrecognized system", "unrecognized system"),
    ],
)
def test_mlaad_acoustic_system_families(source: str, expected: str) -> None:
    assert MLAADDataPrep._normalize_acoustic_system(source) == expected


def test_mlaad_preserves_specific_model_across_family_normalization(
    mlaad_corpus: Path, tmp_path: Path
) -> None:
    path = mlaad_corpus / "fake" / "pt" / "example_tts" / "meta.csv"
    metadata = pd.read_csv(path, sep="|")
    metadata["architecture"] = "facebook/mms-tts-eng"
    metadata["model_name"] = "facebook/mms-tts-eng"
    metadata.to_csv(path, sep="|", index=False)
    dataset = _prepare(mlaad_corpus, tmp_path / "out")
    segments = dataset.segments().df
    tts = segments.loc[segments.component.eq("tts")].iloc[0]
    assert tts.acoustic_system == "MMS-TTS"
    assert tts.deepfake_model == "facebook/mms-tts-eng"
    assert set(dict(dataset.classes())["acoustic_system"].df.index) == {"MMS-TTS"}


def test_mlaad_custom_partition_groups_source_utterance(
    mlaad_corpus: Path, tmp_path: Path
) -> None:
    dataset = _prepare(
        mlaad_corpus,
        tmp_path / "prepared",
        split_strategy="source_utterance",
        train_fraction=0.5,
        dev_fraction=0.25,
    )
    segments = dataset.segments().df
    assert segments.subset.nunique() == 1
    source = segments.source_utterance_id.iloc[0]
    assert (
        MLAADDataPrep._split_for_source(source, 0, 0.5, 0.25) == segments.subset.iloc[0]
    )


def test_mlaad_rejects_subset_without_custom_split(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="requires split_strategy"):
        MLAADDataPrep(tmp_path, tmp_path / "out", subset="train")


def test_mlaad_rejects_malformed_rows_and_duplicate_ids(
    mlaad_corpus: Path, tmp_path: Path
) -> None:
    metadata_path = mlaad_corpus / "fake" / "pt" / "example_tts" / "meta.csv"
    original = metadata_path.read_text(encoding="utf-8")
    metadata_path.write_text(original + "too|few|fields\n", encoding="utf-8")
    with pytest.raises(ValueError, match="malformed pipe-delimited row"):
        MLAADDataPrep(mlaad_corpus, tmp_path / "bad")._discover_metadata()

    metadata_path.write_text(original, encoding="utf-8")
    duplicate = original.splitlines()[1]
    metadata_path.write_text(original + duplicate + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate audio path"):
        MLAADDataPrep(mlaad_corpus, tmp_path / "duplicate")._discover_metadata()


def test_mlaad_resolves_paths_sanitized_by_to_legal(tmp_path: Path) -> None:
    root = tmp_path / "MLAAD"
    system_dir = "Resemble.ai__April_12th__2025_"
    audio_path = root / "fake" / "de" / system_dir / "sample_file.wav"
    _write_wav(audio_path)
    _write_metadata(
        root / "fake" / "de" / system_dir / "meta.csv",
        [
            {
                "path": "./fake/de/Resemble.ai (April 12th, 2025)/sample file.wav",
                "original_file": SOURCE_UTTERANCE,
                "language": "de",
                "is_original_language": "True",
                "duration": "0.100",
                "training_data": "unknown",
                "model_name": "Resemble.ai (April 12th, 2025)",
                "architecture": "Resemble.ai (April 12th, 2025)",
                "transcript": "A sample transcript.",
            }
        ],
    )

    records, _ = MLAADDataPrep(root, tmp_path / "out")._discover_metadata()

    assert records[0]["audio_relative"] == (
        "fake/de/Resemble.ai__April_12th__2025_/sample_file.wav"
    )
    assert (root / str(records[0]["audio_relative"])).is_file()


def test_mlaad_refuses_kaldi_ids_for_unknown_tts_speaker(
    mlaad_corpus: Path, tmp_path: Path
) -> None:
    prep = MLAADDataPrep(
        mlaad_corpus,
        tmp_path / "prepared",
        components=["tts"],
        use_kaldi_ids=True,
        num_threads=1,
    )
    with pytest.raises(ValueError, match="known speaker"):
        prep._prepare()


def test_mlaad_normalizes_iso_codes_and_aliases() -> None:
    assert MLAADDataPrep._normalize_language("en") == "eng"
    assert MLAADDataPrep._normalize_language("pt") == "por"
    assert MLAADDataPrep._normalize_language("zh") == "zho"
    assert MLAADDataPrep._normalize_language("zh-cn") == "zho"
