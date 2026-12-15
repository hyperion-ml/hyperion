from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
from jsonargparse import ArgumentParser

from hyperion.bin.prepare_data import DataPrep
from hyperion.data_prep import CodecFakeXieDataPrep
from hyperion.utils import HyperDataset, RecordingSet


def _prep(tmp_path: Path, **kwargs) -> CodecFakeXieDataPrep:
    return CodecFakeXieDataPrep(
        tmp_path / "codec-fake-xie-input",
        tmp_path / "out",
        **kwargs,
    )


def test_codec_fake_xie_registers_and_exposes_arguments(tmp_path: Path) -> None:
    assert DataPrep.registry["codec_fake_xie"] is CodecFakeXieDataPrep
    parser = ArgumentParser()
    CodecFakeXieDataPrep.add_class_args(parser)
    parsed = parser.parse_args(
        [
            "--corpus-dir",
            str(tmp_path / "codec-fake-xie-input"),
            "--output-dir",
            str(tmp_path / "prepared"),
            "--subset",
            "eval_resynth",
        ]
    )
    assert parsed.subset == "eval_resynth"


def test_codec_fake_xie_does_not_require_version_in_corpus_path(
    tmp_path: Path,
) -> None:
    prep = _prep(tmp_path)
    assert prep.corpus_dir == tmp_path / "codec-fake-xie-input"
    assert not hasattr(prep, "dataset_version")


def test_codec_fake_xie_segment_ids_are_version_neutral(tmp_path: Path) -> None:
    prep = _prep(tmp_path)
    protocol_path = prep.corpus_dir / "label" / "train.txt"
    protocol_path.parent.mkdir(parents=True)
    protocol_path.write_text("F01_p276_290.wav fake 1\n")
    audio_path = prep.corpus_dir / "train" / "F01_p276_290.wav"
    audio_path.parent.mkdir(parents=True)
    audio_path.touch()

    row = prep._split_rows("train")[0]

    assert row["id"] == "codec_fake_xie-train-F01_p276_290.wav"
    assert "dataset_version" not in row


def test_protocol_parser_handles_crlf_and_missing_final_newline(tmp_path: Path) -> None:
    protocol = tmp_path / "A1.txt"
    protocol.write_bytes(b"L1_p275_117.wav fake L1\r\np302_101.wav real L1")
    rows = CodecFakeXieDataPrep._read_protocol(protocol, "A1")
    assert [
        (row["filename"], row["original_label"], row["system_code"]) for row in rows
    ] == [
        ("L1_p275_117.wav", "fake", "L1"),
        ("p302_101.wav", "real", "L1"),
    ]


def test_reconstruction_and_tts_have_distinct_task_labels(tmp_path: Path) -> None:
    prep = _prep(tmp_path)
    reconstruction = prep._row_metadata(
        "C1",
        {
            "filename": "F01_p276_290.wav",
            "original_label": "fake",
            "system_code": "1",
            "protocol": "C1",
        },
        tmp_path / "F01_p276_290.wav",
        "eval",
        "reconstruction-id",
    )
    assert reconstruction["spoof_det"] == "bonafide"
    assert reconstruction["neural_codec_resynth"] == "Y"
    assert reconstruction["neural_codec_type"] == "SoundStream"
    assert reconstruction["speaker"] == "vctk-p276"

    hifi = prep._row_metadata(
        "C6",
        {
            "filename": "F06_p276_290.wav",
            "original_label": "fake",
            "system_code": "6",
            "protocol": "C6",
        },
        tmp_path / "F06_p276_290.wav",
        "eval",
        "hifi-id",
    )
    assert hifi["neural_codec_type"] == "HiFi-Codec"
    assert hifi["source_system_code"] == "6"
    assert hifi["spoof_det"] == "bonafide"

    tts = prep._row_metadata(
        "A1",
        {
            "filename": "L1_p275_117.wav",
            "original_label": "fake",
            "system_code": "L1",
            "protocol": "A1",
        },
        tmp_path / "L1_p275_117.wav",
        "eval",
        "tts-id",
    )
    assert tts["spoof_det"] == "spoof"
    assert tts["neural_codec_resynth"] == "N"
    assert tts["neural_codec_type"] == "EnCodec"
    assert tts["spoof_method"] == "TTS"
    assert tts["speaker"] is None

    a3 = prep._row_metadata(
        "A3",
        {
            "filename": "69630.wav",
            "original_label": "fake",
            "system_code": "L3",
            "protocol": "A3",
        },
        tmp_path / "69630.wav",
        "a3",
        "a3-id",
    )
    assert a3["spoof_det"] == "spoof"
    assert a3["neural_codec_type"] == "EnCodec"
    assert a3["acoustic_system"] == "AudioGen"
    assert a3["language"] is None


def test_original_codec_type_is_null_and_train_reconstruction_is_bonafide(
    tmp_path: Path,
) -> None:
    prep = _prep(tmp_path)
    original = prep._row_metadata(
        "train",
        {
            "filename": "SSB13650058.wav",
            "original_label": "real",
            "system_code": "0",
            "protocol": "train",
        },
        tmp_path / "SSB13650058.wav",
        "train",
        "original-id",
    )
    reconstructed = prep._row_metadata(
        "train",
        {
            "filename": "F04_SSB13650058.wav",
            "original_label": "fake",
            "system_code": "4",
            "protocol": "train",
        },
        tmp_path / "F04_SSB13650058.wav",
        "train",
        "reconstruction-id",
    )
    assert original["neural_codec_type"] is None
    assert original["original_spoof_det"] == "bonafide"
    assert original["neural_codec_resynth"] == "N"
    assert reconstructed["spoof_det"] == "bonafide"
    assert reconstructed["original_spoof_det"] == "spoof"
    assert reconstructed["neural_codec_resynth"] == "Y"
    assert reconstructed["language"] == "cmn"


def test_speech_detection_and_resynthesis_keys_use_separate_labels() -> None:
    frame = pd.DataFrame(
        {
            "id": ["original", "reconstruction", "tts"],
            "spoof_det": ["bonafide", "bonafide", "spoof"],
            "neural_codec_resynth": ["N", "Y", "N"],
        }
    )
    spoof_key = CodecFakeXieDataPrep._make_key(frame, "spoof_det")
    resynth_key = CodecFakeXieDataPrep._make_key(frame.iloc[:2], "resynth")
    assert spoof_key.tar.tolist() == [[True, True, False]]
    assert resynth_key.tar.tolist() == [[True, False]]


@pytest.mark.parametrize(
    "subset", ["train", "dev", "eval", "eval_resynth", "eval_tts", "all", "a3"]
)
def test_component_usage_survives_preparation_and_reload(
    tmp_path: Path, monkeypatch, subset: str
) -> None:
    root = tmp_path / "corpus"
    (root / "label").mkdir(parents=True)
    protocols = ["train", "dev", "A1", "A2", "A3"] + [f"C{i}" for i in range(1, 8)]
    for protocol in protocols:
        if protocol.startswith("A"):
            code = f"L{protocol[1:]}"
            filename = f"{code}_p276_290.wav"
            original_code = code
        else:
            code = protocol[1:] if protocol.startswith("C") else "4"
            filename = f"F0{code}_p276_290.wav"
            original_code = "0"
        (root / "label" / f"{protocol}.txt").write_text(
            f"p276_290.wav real {original_code}\n{filename} fake {code}\n"
        )
        audio_dir = root / ("A3_fake" if protocol == "A3" else protocol)
        audio_dir.mkdir()
        for name in ("p276_290.wav", filename):
            sf.write(audio_dir / name, np.zeros(160, dtype=np.float32), 16000)

    def inspect_audio(recordings, num_threads):
        # Read actual fixture audio without the multiprocessing progress manager.
        infos = [sf.info(path) for path in recordings["storage_path"]]
        recordings["sample_freq"] = [info.samplerate for info in infos]
        recordings["duration"] = [info.duration for info in infos]

    monkeypatch.setattr(RecordingSet, "get_durations", inspect_audio)
    output = tmp_path / "prepared"
    CodecFakeXieDataPrep(root, output, subset=subset, num_threads=1).prepare()
    dataset = HyperDataset.load(output, lazy=False)
    segments = dataset.segments().df
    originals = segments.original_spoof_det.eq("bonafide")
    reconstructed = segments.neural_codec_resynth.eq("Y")
    generated = segments.spoof_det.eq("spoof")
    assert originals.any()
    assert (
        segments.loc[originals, ["vocoder_used", "neural_codec_used"]]
        .eq("N")
        .all()
        .all()
    )
    assert segments.loc[~originals, "neural_codec_used"].eq("Y").all()
    # EnCodec/SoundStream reconstructions and canonical VALL-E/AudioGen have
    # direct waveform decoders; an unidentified decoder stays unknown.
    direct = segments.neural_codec_type.isin(["EnCodec", "SoundStream"])
    direct &= ~segments.acoustic_system.eq("VALL-E X").fillna(False)
    assert segments.loc[direct, "vocoder_used"].eq("N").all()
    unknown_decoder = reconstructed & segments.neural_codec_type.isin(
        ["SpeechTokenizer", "FunCodec", "AudioDec", "HiFi-Codec"]
    )
    assert segments.loc[unknown_decoder, "vocoder_used"].isna().all()
    assert not (reconstructed & generated).any()
    assert not segments.empty
