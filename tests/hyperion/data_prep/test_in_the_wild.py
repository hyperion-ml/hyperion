from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
from jsonargparse import ArgumentParser

from hyperion.bin.prepare_data import DataPrep
from hyperion.data_prep import InTheWildDataPrep
from hyperion.utils import HyperDataset


def _write_wav(path: Path, sample_rate: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.zeros(sample_rate // 10, dtype=np.float32), sample_rate)


@pytest.fixture
def in_the_wild_corpus(tmp_path: Path) -> Path:
    root = tmp_path / "in_the_wild"
    _write_wav(root / "real one.wav")
    _write_wav(root / "fake.wav", 24000)
    pd.DataFrame(
        {
            "file": ["real one.wav", "fake.wav"],
            "speaker": ["Alec Guinness", "Alec Guinness"],
            "label": ["bona-fide", "spoof"],
        }
    ).to_csv(root / "meta.csv", index=False, encoding="utf-8-sig")
    return root


def _prepare(root: Path, output: Path, **kwargs) -> HyperDataset:
    InTheWildDataPrep(root, output, num_threads=2, **kwargs).prepare()
    return HyperDataset.load(output, lazy=False)


def test_in_the_wild_registration_and_cli() -> None:
    assert DataPrep.registry["in_the_wild"] is InTheWildDataPrep
    parser = ArgumentParser()
    InTheWildDataPrep.add_class_args(parser)
    args = parser.parse_args(["--corpus-dir", "/tmp/in", "--output-dir", "/tmp/out"])
    assert args.subset == "eval"
    assert parser.get_defaults()["subset"] == "eval"


def test_in_the_wild_metadata_and_trial_round_trip(
    in_the_wild_corpus: Path, tmp_path: Path
) -> None:
    output = tmp_path / "prepared"
    dataset = _prepare(
        in_the_wild_corpus, output, target_sample_freq=8000, use_kaldi_ids=True
    )
    segments = dataset.segments().df
    recordings = dataset.recordings().df
    assert len(segments) == len(recordings) == 2
    assert segments.index.is_unique
    assert segments.index.str.startswith(
        "in_the_wild-Alec%20Guinness-in_the_wild-"
    ).all()
    bona_id = segments.index[segments.spoof_det.eq("bonafide")][0]
    spoof_id = segments.index[segments.spoof_det.eq("spoof")][0]
    assert segments.loc[bona_id, "speaker"] == segments.loc[spoof_id, "speaker"]
    assert segments.loc[bona_id, "spoof_det"] == "bonafide"
    assert segments.loc[spoof_id, "spoof_det"] == "spoof"
    assert pd.isna(segments.loc[bona_id, "spoof_system"])
    assert segments.loc[spoof_id, "spoof_system"] == "in_the_wild-unknown"
    assert segments.loc[spoof_id, "spoof_access"] == "LA"
    assert segments.loc[spoof_id, "spoof_method"] == "unknown"
    assert segments.loc[spoof_id, "acoustic_system"] == "unknown"
    assert segments.loc[spoof_id, "vocoder"] == "unknown"
    assert segments.source_type.isna().all()
    assert segments.neural_codec_type.isna().all()
    assert set(segments.neural_codec_resynth) == {"N"}
    assert "content_type" not in segments
    assert recordings.loc[spoof_id, "sample_freq"] == 24000
    assert recordings.loc[spoof_id, "target_sample_freq"] == 8000
    assert segments.loc[spoof_id, "original_bandwidth"] == 12000
    assert segments.loc[bona_id, "original_label"] == "bona-fide"

    speaker_classes = dict(dataset.classes())["speaker"].df
    assert (
        speaker_classes.loc[segments.loc[bona_id, "speaker"], "name"] == "Alec Guinness"
    )
    trials = dict(dataset.trials())["trials_spoof_det_eval"]
    assert list(trials.model_set) == ["bonafide"]
    expected = segments.loc[trials.seg_set, "spoof_det"].eq("bonafide").to_numpy()
    np.testing.assert_array_equal(trials.tar[0], expected)
    np.testing.assert_array_equal(trials.non[0], ~expected)
    assert (output / ".done").is_file()


def test_in_the_wild_missing_and_unlisted_audio_are_skipped(
    in_the_wild_corpus: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _write_wav(in_the_wild_corpus / "not-listed.wav")
    metadata = pd.read_csv(in_the_wild_corpus / "meta.csv")
    metadata.loc[0, "file"] = "missing.wav"
    metadata.to_csv(in_the_wild_corpus / "meta.csv", index=False)
    # Keep both classes represented after the missing row is discarded.
    metadata.loc[0, "label"] = "spoof"
    metadata.to_csv(in_the_wild_corpus / "meta.csv", index=False)

    prep = InTheWildDataPrep(in_the_wild_corpus, tmp_path / "prepared")
    with pytest.raises(ValueError, match="no usable bonafide"):
        prep._read_metadata()
    assert "missing audio files" in caplog.text
    assert "unlisted In-The-Wild WAV" in caplog.text


@pytest.mark.parametrize(
    "rows, message",
    [
        ([("../escape.wav", "speaker", "spoof")], "flat WAV names"),
        ([("one.wav", "speaker", "unknown")], "Unsupported In-The-Wild labels"),
        (
            [("one.wav", "speaker", "spoof"), ("one.wav", "other", "bona-fide")],
            "Duplicate file entries",
        ),
    ],
)
def test_in_the_wild_rejects_invalid_metadata(
    tmp_path: Path, rows, message: str
) -> None:
    root = tmp_path / "corpus"
    root.mkdir()
    pd.DataFrame(rows, columns=["file", "speaker", "label"]).to_csv(
        root / "meta.csv", index=False
    )
    with pytest.raises(ValueError, match=message):
        InTheWildDataPrep(root, tmp_path / "out")._read_metadata()


def test_in_the_wild_unreadable_audio_error_names_file(
    in_the_wild_corpus: Path, tmp_path: Path
) -> None:
    (in_the_wild_corpus / "fake.wav").write_bytes(b"not audio")
    prep = InTheWildDataPrep(in_the_wild_corpus, tmp_path / "out", num_threads=1)
    with pytest.raises(RuntimeError, match="fake.wav"):
        prep.prepare()
    assert not (tmp_path / "out" / ".done").exists()
