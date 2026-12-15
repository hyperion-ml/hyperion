"""Evidence precedence and unknowns for recording-level component usage."""

import pandas as pd
import pytest

from hyperion.data_prep.spoof_components import add_component_usage
from hyperion.utils import HyperDataset, SegmentSet


def test_recording_processing_overrides_architecture_defaults(tmp_path):
    segments = SegmentSet(
        pd.DataFrame(
            {
                "id": ["clean", "processed", "concatenation", "codec_and_vocoder"],
                "acoustic_system": ["YourTTS", "YourTTS", "MaryTTS", "VALL-E 2"],
                "neural_codec_type": [None, "EnCodec", None, "EnCodec"],
            }
        )
    )
    classes = add_component_usage(segments)
    assert segments["vocoder_used"].tolist() == ["Y", "Y", "N", "Y"]
    assert segments["neural_codec_used"].tolist() == ["N", "Y", "N", "Y"]
    HyperDataset(segments, classes=classes).save(tmp_path / "out")
    loaded = HyperDataset.load(tmp_path / "out", lazy=False)
    assert set(loaded.classes_value("neural_codec_used").df.index) == {"Y", "N"}


def test_unknowns_are_not_negative_resynthesis_flags_or_bonafide_labels():
    segments = SegmentSet(
        pd.DataFrame(
            {
                "id": ["unknown", "reconstruction", "named", "original"],
                "spoof_det": ["spoof", "bonafide", "spoof", "bonafide"],
                "vocoder_resynth": ["N", True, None, False],
                "neural_codec_resynth": [False, "Y", "N", None],
                "vocoder": [None, None, "unknown", None],
                "neural_codec_type": [None, None, "EnCodec", None],
            }
        )
    )
    originals = pd.Series([False, False, False, True], index=segments.index)
    add_component_usage(segments, known_originals=originals)
    assert segments.loc["unknown", ["vocoder_used", "neural_codec_used"]].isna().all()
    assert segments.loc["reconstruction", "vocoder_used"] == "Y"
    assert segments.loc["reconstruction", "neural_codec_used"] == "Y"
    assert pd.isna(segments.loc["named", "vocoder_used"])
    assert segments.loc["named", "neural_codec_used"] == "Y"
    assert segments.loc["original", "vocoder_used"] == "N"
    assert segments.loc["original", "neural_codec_used"] == "N"


def test_dataset_attack_overrides_shared_family():
    segments = SegmentSet(
        pd.DataFrame(
            {
                "id": ["A05", "A17"],
                "acoustic_system": ["VAE_VC", "VAE_VC"],
                "vocoder": ["WORLD", None],
            }
        )
    )
    add_component_usage(segments, vocoder_default=segments["id"].map({"A17": "N"}))
    assert segments["vocoder_used"].tolist() == ["Y", "N"]
    assert segments["neural_codec_used"].eq("N").all()


@pytest.mark.parametrize(
    "field,evidence",
    [
        ("vocoder_used", {"vocoder": "HiFi-GAN"}),
        ("neural_codec_used", {"neural_codec_type": "EnCodec"}),
        ("vocoder_used", {"vocoder_resynth": "Y"}),
        ("neural_codec_used", {"neural_codec_resynth": True}),
    ],
)
def test_contradictory_explicit_flags_identify_recording(field, evidence):
    segments = SegmentSet(
        pd.DataFrame([{"id": "bad-recording", field: "N", **evidence}])
    )
    with pytest.raises(ValueError, match=f"Conflicting {field}.*bad-recording"):
        add_component_usage(segments)


def test_all_unknown_columns_survive_without_empty_class_tables(tmp_path):
    segments = SegmentSet(
        pd.DataFrame({"id": ["commercial"], "acoustic_system": ["OpenAI-TTS-2024"]})
    )
    classes = add_component_usage(segments)
    assert not classes
    HyperDataset(segments, classes=classes).save(tmp_path / "unknown")
    saved = pd.read_csv(tmp_path / "unknown/segments.csv")
    assert saved[["vocoder_used", "neural_codec_used"]].isna().all().all()


def test_unknown_decoder_does_not_disable_codec_use():
    segments = SegmentSet(
        pd.DataFrame(
            {"id": ["ns2", "tts"], "acoustic_system": ["NaturalSpeech2", "Chatterbox"]}
        )
    )
    add_component_usage(segments)
    assert segments.loc["ns2", "neural_codec_used"] == "Y"
    assert pd.isna(segments.loc["ns2", "vocoder_used"])
    assert segments.loc["tts", "vocoder_used"] == "Y"
    assert pd.isna(segments.loc["tts", "neural_codec_used"])


def test_invalid_flag_names_recording_and_column():
    segments = SegmentSet(pd.DataFrame({"id": ["broken"], "vocoder_used": ["maybe"]}))
    with pytest.raises(ValueError, match="Invalid vocoder_used.*broken.*MAYBE"):
        add_component_usage(segments)


@pytest.mark.parametrize(
    "evidence",
    [
        {"vocoder_used": "Y"},
        {"neural_codec_used": True},
        {"vocoder_resynth": "Y"},
        {"neural_codec_type": "EnCodec"},
    ],
)
def test_verified_original_rejects_processing_evidence(evidence):
    segments = SegmentSet(pd.DataFrame([{"id": "original", **evidence}]))
    before = segments.df.copy(deep=True)
    with pytest.raises(ValueError, match="Conflicting .*original"):
        add_component_usage(segments, known_originals=pd.Series({"original": True}))
    # In particular, a codec conflict must not leave a newly written vocoder flag.
    pd.testing.assert_frame_equal(segments.df, before)


def test_recording_defaults_align_by_id_after_sorting():
    segments = SegmentSet(
        pd.DataFrame(
            {
                "id": ["z-tts", "a-original", "m-reconstruction"],
                "acoustic_system": ["VALL-E", None, None],
                "neural_codec_resynth": ["N", "N", "Y"],
            }
        )
    )
    defaults = pd.Series({"m-reconstruction": "Y", "z-tts": "N"})
    originals = pd.Series({"a-original": True})
    segments.sort()
    add_component_usage(segments, vocoder_default=defaults, known_originals=originals)
    assert segments.loc["z-tts", ["vocoder_used", "neural_codec_used"]].tolist() == [
        "N",
        "Y",
    ]
    assert segments.loc[
        "a-original", ["vocoder_used", "neural_codec_used"]
    ].tolist() == ["N", "N"]
    assert segments.loc[
        "m-reconstruction", ["vocoder_used", "neural_codec_used"]
    ].tolist() == ["Y", "Y"]
