from pathlib import Path

import pandas as pd
import pytest

from hyperion.data_prep import CodecFakeWuDataPrep
from hyperion.data_prep.data_prep import DataPrep
from hyperion.utils import HyperDataset


@pytest.fixture
def codec_fake_wu_metadata() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": ["p225-a", "p226-a", "p229-a", "p227-a", "p228-a"],
            "speaker": ["p225", "p226", "p229", "p227", "p228"],
            "split": ["train"] * 5,
        }
    )


def test_codec_fake_wu_is_registered_with_new_cli_name() -> None:
    assert CodecFakeWuDataPrep.dataset_name() == "codec_fake_wu"
    assert DataPrep.registry["codec_fake_wu"] is CodecFakeWuDataPrep
    assert "fake_codec" not in DataPrep.registry


@pytest.mark.parametrize(
    "subset,expected_speakers",
    [
        ("all", {"p225", "p226", "p227", "p228", "p229"}),
        ("train", {"p225"}),
        ("dev", {"p226", "p229"}),
        ("eval", {"p227", "p228"}),
    ],
)
def test_codec_fake_wu_selects_paper_speaker_splits(
    tmp_path: Path,
    codec_fake_wu_metadata: pd.DataFrame,
    subset: str,
    expected_speakers: set,
) -> None:
    prep = CodecFakeWuDataPrep(
        hf_data_path=None,
        corpus_dir=tmp_path / "corpus",
        output_dir=tmp_path / subset,
        subset=subset,
    )

    selected = prep._select_subset(codec_fake_wu_metadata)

    assert set(selected.speaker) == expected_speakers
    assert set(selected.split) == {"train"}
    assert len(selected) == len(expected_speakers)


@pytest.mark.parametrize("subset", ["dev", "eval"])
def test_codec_fake_wu_requires_both_speakers_for_held_out_splits(
    tmp_path: Path, codec_fake_wu_metadata: pd.DataFrame, subset: str
) -> None:
    missing_speaker = "p229" if subset == "dev" else "p228"
    metadata = codec_fake_wu_metadata.loc[
        codec_fake_wu_metadata.speaker != missing_speaker
    ]
    prep = CodecFakeWuDataPrep(
        hf_data_path=None,
        corpus_dir=tmp_path / "corpus",
        output_dir=tmp_path / subset,
        subset=subset,
    )

    with pytest.raises(ValueError, match="speakers are missing"):
        prep._select_subset(metadata)


def test_codec_fake_wu_rejects_unknown_subset(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="subset must be one of"):
        CodecFakeWuDataPrep(
            hf_data_path=None,
            corpus_dir=tmp_path / "corpus",
            output_dir=tmp_path / "bad",
            subset="validation",
        )


def test_codec_fake_wu_saves_canonical_subset_without_hf_split_column(
    tmp_path: Path, codec_fake_wu_metadata: pd.DataFrame
) -> None:
    metadata = codec_fake_wu_metadata.assign(
        storage_path=codec_fake_wu_metadata["id"] + ".flac",
        codec="genuine",
        sample_freq=16000,
        spoof_det="bonafide",
        language="english",
        spoof_access=pd.NA,
        duration=1.0,
        config="default",
    )
    prep = CodecFakeWuDataPrep(
        hf_data_path=None,
        corpus_dir=tmp_path / "corpus",
        output_dir=tmp_path / "dev",
        subset="dev",
    )

    prep._prepare_from_meta(metadata)

    segments = pd.read_csv(tmp_path / "dev" / "segments.csv")
    assert set(segments.speaker) == {"vctk-p226", "vctk-p229"}
    assert set(segments.subset) == {"dev"}
    assert "split" not in segments.columns


@pytest.mark.parametrize(
    "codec,expected_type",
    [
        ("SpeechTokenizer", "SpeechTokenizer"),
        ("academicodec_hifi_16k_320d", "HiFi-Codec"),
        ("academicodec_hifi_16k_320d_large_uni", "HiFi-Codec"),
        ("academicodec_hifi_24k_320d", "HiFi-Codec"),
        ("academicodec_unrecognized", "unknown_codec"),
        ("audiodec_24k_320d", "AudioDec"),
        ("descript-audio-codec-16khz", "DAC"),
        ("encodec_24khz", "EnCodec"),
        ("funcodec-funcodec_zh_en_general_16k_nq32ds640", "FunCodec"),
    ],
)
def test_codec_fake_wu_normalizes_reconstruction_metadata(
    tmp_path: Path, codec: str, expected_type: str
) -> None:
    metadata = pd.DataFrame(
        {
            "id": ["original", "resynth"],
            "speaker": ["p225", "p225"],
            "storage_path": ["original.flac", "resynth.flac"],
            "duration": [1.0, 1.1],
            "sample_freq": [16000, 16000],
            "codec": ["genuine", codec],
            "spoof_det": ["bonafide", "spoof"],
            "spoof_access": [pd.NA, "LA"],
            "language": ["english", "english"],
            "config": ["default", "default"],
            "split": ["train", "train"],
        }
    )

    normalized = CodecFakeWuDataPrep._normalize_metadata(metadata)

    assert normalized.spoof_det.tolist() == ["bonafide", "bonafide"]
    assert normalized.neural_codec_resynth.tolist() == ["N", "Y"]
    assert pd.isna(normalized.neural_codec_type.iloc[0])
    assert normalized.neural_codec_type.iloc[1] == expected_type
    assert normalized.original_label.tolist() == ["bonafide", "spoof"]
    assert normalized.codec.tolist() == ["genuine", codec]
    assert normalized.spoof_access.isna().all()
    assert "neural_codec_resynth" not in metadata


def test_codec_fake_wu_normalizes_fresh_source_label_and_is_idempotent() -> None:
    metadata = pd.DataFrame(
        {
            "id": ["generated"],
            "codec": ["funcodec-config"],
            "spoof_det": ["spoofing"],
        }
    )

    first = CodecFakeWuDataPrep._normalize_metadata(metadata)
    second = CodecFakeWuDataPrep._normalize_metadata(first)

    assert first.original_label.tolist() == ["spoofing"]
    assert second.original_label.tolist() == ["spoofing"]
    assert second.spoof_det.tolist() == ["bonafide"]
    assert second.neural_codec_resynth.tolist() == ["Y"]
    assert second.neural_codec_type.tolist() == ["FunCodec"]


def test_codec_fake_wu_does_not_invent_missing_source_labels() -> None:
    metadata = pd.DataFrame({"codec": ["encodec_24khz"]})
    first = CodecFakeWuDataPrep._normalize_metadata(metadata)
    second = CodecFakeWuDataPrep._normalize_metadata(first)
    assert pd.isna(first.original_spoof_det.iloc[0])
    assert pd.isna(second.original_spoof_det.iloc[0])
    assert pd.isna(second.original_label.iloc[0])
    assert second.spoof_det.iloc[0] == "bonafide"


@pytest.mark.parametrize("codec", ["unlisted-codec", None])
def test_codec_fake_wu_uses_unknown_codec_for_unavailable_reconstruction(
    codec: str | None,
) -> None:
    metadata = pd.DataFrame({"codec": [codec], "spoof_det": ["spoof"]})

    normalized = CodecFakeWuDataPrep._normalize_metadata(metadata)

    assert normalized.neural_codec_resynth.tolist() == ["Y"]
    assert normalized.neural_codec_type.tolist() == ["unknown_codec"]


@pytest.mark.parametrize(
    "metadata",
    [
        {"codec": ["funcodec-config"], "spoof_det": ["bonafide"]},
        {"codec": ["genuine"], "spoof_det": ["spoofing"]},
        {"codec": [None], "spoof_det": [None]},
    ],
)
def test_codec_fake_wu_rejects_contradictory_or_ambiguous_metadata(
    metadata: dict,
) -> None:
    with pytest.raises(ValueError):
        CodecFakeWuDataPrep._normalize_metadata(pd.DataFrame(metadata))


def test_codec_fake_wu_saves_normalized_columns_and_class_tables(
    tmp_path: Path,
) -> None:
    metadata = pd.DataFrame(
        {
            "id": ["original", "resynth"],
            "speaker": ["p225", "p225"],
            "storage_path": ["original.flac", "resynth.flac"],
            "duration": [1.0, 1.0],
            "sample_freq": [16000, 24000],
            "codec": ["genuine", "encodec_24khz"],
            "spoof_det": ["bonafide", "spoof"],
            "spoof_access": [None, "LA"],
            "language": ["english", "english"],
        }
    )
    prep = CodecFakeWuDataPrep(
        hf_data_path=None,
        corpus_dir=tmp_path / "corpus",
        output_dir=tmp_path / "prepared",
    )

    prep._prepare_from_meta(metadata)
    dataset = HyperDataset.load(tmp_path / "prepared", lazy=False)
    segments = dataset.segments().df

    assert segments.spoof_det.tolist() == ["bonafide", "bonafide"]
    assert segments.original_spoof_det.tolist() == ["bonafide", "spoof"]
    assert segments.neural_codec_resynth.tolist() == ["N", "Y"]
    assert segments.neural_codec_used.tolist() == ["N", "Y"]
    assert segments.vocoder_used.tolist() == ["N", "N"]
    assert pd.isna(segments.neural_codec_type.iloc[0])
    assert segments.neural_codec_type.iloc[1] == "EnCodec"
    assert segments.codec.tolist() == ["genuine", "encodec_24khz"]
    assert segments.original_bandwidth.tolist() == [8000, 12000]
    assert segments.language.tolist() == ["eng", "eng"]
    assert segments.speaker.tolist() == ["vctk-p225", "vctk-p225"]
    classes = dict(dataset.classes())
    assert set(classes) == {
        "speaker",
        "language",
        "spoof_det",
        "original_spoof_det",
        "codec",
        "neural_codec_resynth",
        "neural_codec_type",
        "vocoder_used",
        "neural_codec_used",
    }
    assert classes["spoof_det"].df.id.tolist() == ["bonafide", "spoof"]
    assert classes["language"].df.id.tolist() == ["eng"]
    assert classes["speaker"].df.id.tolist() == ["vctk-p225"]
    assert classes["neural_codec_resynth"].df.id.tolist() == ["N", "Y"]
    assert classes["neural_codec_type"].df.id.tolist() == ["EnCodec"]
