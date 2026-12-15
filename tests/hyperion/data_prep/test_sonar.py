from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
from jsonargparse import ArgumentParser

from hyperion.bin.prepare_data import DataPrep
from hyperion.data_prep import SONARDataPrep
from hyperion.utils import HyperDataset


def _write_wav(path: Path, sample_rate: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.zeros(sample_rate // 10, dtype=np.float32), sample_rate)


@pytest.fixture
def sonar_corpus(tmp_path: Path) -> Path:
    root = tmp_path / "SONAR"
    _write_wav(root / "AudioGen" / "0.wav")
    _write_wav(root / "FlashSpeech" / "0.wav", 22050)
    _write_wav(root / "NaturalSpeech3" / "0.wav", 22050)
    _write_wav(root / "OpenAI" / "alloy_0.wav", 24000)
    _write_wav(root / "VALLE" / "vctk_p233_ours.wav", 24000)
    _write_wav(root / "VALLE" / "librispeech_1089-134686-0004_ours.wav", 24000)
    _write_wav(root / "VALLE" / "valle2_hard_samples_0_valle.0.wav", 24000)
    _write_wav(root / "VALLE" / "mystery_10.wav", 16000)
    _write_wav(root / "xTTS" / "1963_0.wav", 24000)
    _write_wav(root / "real_samples" / "1089_134686_000002_000001.wav", 24000)
    (root / "seedtts.csv").write_text("not an audio inventory\n")
    (root / "README.md").write_text("ignored\n")
    return root


def _prepare(root: Path, output: Path, subset: str = "eval", **kwargs):
    SONARDataPrep(root, output, subset=subset, num_threads=2, **kwargs).prepare()
    return HyperDataset.load(output, lazy=False)


def test_sonar_registration_and_cli_arguments() -> None:
    assert DataPrep.registry["sonar"] is SONARDataPrep
    parser = ArgumentParser()
    SONARDataPrep.add_class_args(parser)
    args = parser.parse_args(
        [
            "--corpus-dir",
            "/tmp/in",
            "--output-dir",
            "/tmp/out",
            "--subset",
            "eval_speech",
        ]
    )
    assert args.subset == "eval_speech"
    assert parser.get_defaults()["subset"] == "eval"


def test_sonar_eval_metadata_trials_and_round_trip(
    sonar_corpus: Path, tmp_path: Path
) -> None:
    dataset = _prepare(sonar_corpus, tmp_path / "prepared", target_sample_freq=8000)
    segments = dataset.segments().df
    recordings = dataset.recordings().df
    assert len(segments) == len(recordings) == 10
    assert segments.index.is_unique
    assert segments.index.str.startswith("sonar-").all()
    assert "sonar-AudioGen-0" in segments.index
    assert "sonar-FlashSpeech-0" in segments.index
    assert segments.loc["sonar-AudioGen-0", "spoof_det"] == "spoof"
    assert segments.loc["sonar-AudioGen-0", "neural_codec_used"] == "Y"
    assert segments.loc["sonar-AudioGen-0", "vocoder_used"] == "N"
    valle2 = segments.loc[segments.acoustic_system.eq("VALL-E 2")].iloc[0]
    assert valle2.vocoder_used == "Y" and valle2.neural_codec_used == "Y"
    cloud = segments.loc[segments.acoustic_system.eq("OpenAI-TTS-2024")].iloc[0]
    assert pd.isna(cloud.vocoder_used) and pd.isna(cloud.neural_codec_used)
    assert "content_type" not in segments
    assert not (tmp_path / "prepared" / "content_type.csv").exists()
    assert segments.loc["sonar-AudioGen-0", "source_type"] == "synth_enviromental_sound"
    assert (
        segments.loc[segments.spoof_det.eq("bonafide"), "source_type"]
        .eq("read_speech")
        .all()
    )
    assert (
        segments.loc[
            segments.spoof_det.eq("spoof") & segments.spoof_system.ne("sonar-AudioGen"),
            "source_type",
        ]
        .eq("tts")
        .all()
    )
    assert set(pd.read_csv(tmp_path / "prepared" / "source_type.csv").id) == {
        "read_speech",
        "tts",
        "synth_enviromental_sound",
    }
    assert segments.loc["sonar-AudioGen-0", "spoof_method"] == "TTA"
    assert segments.loc["sonar-AudioGen-0", "neural_codec_type"] == "EnCodec"
    assert pd.isna(segments.loc["sonar-AudioGen-0", "language"])
    assert pd.isna(segments.loc["sonar-FlashSpeech-0", "spoof_method"])
    assert pd.isna(segments.loc["sonar-FlashSpeech-0", "vocoder"])
    assert segments.loc["sonar-FlashSpeech-0", "neural_codec_type"] == "EnCodec"
    assert segments.loc["sonar-NaturalSpeech3-0", "neural_codec_type"] == "FACodec"
    assert (
        segments.loc["sonar-real_samples-1089_134686_000002_000001", "spoof_det"]
        == "bonafide"
    )
    assert (
        segments.loc["sonar-real_samples-1089_134686_000002_000001", "speaker"]
        == "libri-1089"
    )
    assert pd.isna(segments.loc["sonar-xTTS-1963_0", "speaker"])
    assert segments.loc["sonar-xTTS-1963_0", "acoustic_system"] == "XTTS-v2"
    assert segments.loc["sonar-OpenAI-alloy_0", "acoustic_system"] == "OpenAI-TTS-2024"
    assert segments.loc["sonar-xTTS-1963_0", "tts_vc_target_speaker"] == "libri-1963"
    assert pd.isna(segments.loc["sonar-VALLE-vctk_p233_ours", "speaker"])
    assert (
        segments.loc["sonar-VALLE-vctk_p233_ours", "tts_vc_target_speaker"]
        == "vctk-p233"
    )
    assert segments.loc["sonar-VALLE-vctk_p233_ours", "neural_codec_type"] == "EnCodec"
    assert segments.loc["sonar-VALLE-vctk_p233_ours", "neural_codec_resynth"] == "N"
    assert (
        segments.loc[
            "sonar-VALLE-librispeech_1089-134686-0004_ours", "tts_vc_target_speaker"
        ]
        == "libri-1089"
    )
    assert (
        segments.loc["sonar-VALLE-valle2_hard_samples_0_valle.0", "acoustic_system"]
        == "VALL-E 2"
    )
    assert (
        segments.loc["sonar-VALLE-valle2_hard_samples_0_valle.0", "neural_codec_type"]
        == "EnCodec"
    )
    assert pd.isna(segments.loc["sonar-VALLE-mystery_10", "speaker"])
    assert set(segments.neural_codec_resynth) == {"N"}
    assert recordings.loc["sonar-FlashSpeech-0", "sample_freq"] == 22050
    assert recordings.loc["sonar-FlashSpeech-0", "target_sample_freq"] == 8000
    assert segments.loc["sonar-FlashSpeech-0", "original_bandwidth"] == 11025
    assert segments.loc["sonar-OpenAI-alloy_0", "original_bandwidth"] == 12000
    assert (
        segments.loc[
            "sonar-real_samples-1089_134686_000002_000001", "original_bandwidth"
        ]
        == 12000
    )

    trials = dict(dataset.trials())
    assert set(trials) == {
        "trials_spoof_det_eval",
        "trials_spoof_det_eval_AudioGen",
        "trials_spoof_det_eval_FlashSpeech",
        "trials_spoof_det_eval_NaturalSpeech3",
        "trials_spoof_det_eval_OpenAI",
        "trials_spoof_det_eval_VALLE",
        "trials_spoof_det_eval_xTTS",
    }
    overall = trials["trials_spoof_det_eval"]
    expected_targets = (
        segments.loc[overall.seg_set, "spoof_det"].eq("bonafide").to_numpy()
    )
    np.testing.assert_array_equal(overall.tar[0], expected_targets)
    np.testing.assert_array_equal(overall.non[0], ~expected_targets)
    flash_key = trials["trials_spoof_det_eval_FlashSpeech"]
    assert set(flash_key.seg_set) == set(
        segments.index[
            segments.spoof_det.eq("bonafide")
            | segments.spoof_system.eq("sonar-FlashSpeech")
        ]
    )
    assert len(segments.loc[segments.spoof_det.eq("bonafide")]) == 1
    assert (tmp_path / "prepared" / ".done").is_file()


def test_sonar_eval_speech_excludes_audiogen_and_keeps_shared_ids(
    sonar_corpus: Path, tmp_path: Path
) -> None:
    eval_data = _prepare(sonar_corpus, tmp_path / "eval", subset="eval")
    speech_data = _prepare(sonar_corpus, tmp_path / "eval_speech", subset="eval_speech")
    eval_segments = eval_data.segments().df
    speech_segments = speech_data.segments().df
    assert "sonar-AudioGen-0" in eval_segments.index
    assert "sonar-AudioGen-0" not in speech_segments.index
    shared_ids = set(eval_segments.index) & set(speech_segments.index)
    assert shared_ids == set(speech_segments.index)
    pd.testing.assert_frame_equal(
        eval_segments.loc[sorted(shared_ids)].sort_index(),
        speech_segments.loc[sorted(shared_ids)].sort_index(),
    )
    assert "trials_spoof_det_eval_AudioGen" not in dict(speech_data.trials())


def test_sonar_kaldi_ids_require_known_speaker(
    sonar_corpus: Path, tmp_path: Path
) -> None:
    prep = SONARDataPrep(
        sonar_corpus,
        tmp_path / "prepared",
        use_kaldi_ids=True,
        num_threads=1,
    )
    with pytest.raises(ValueError, match="requires a known speaker"):
        prep._discover()
