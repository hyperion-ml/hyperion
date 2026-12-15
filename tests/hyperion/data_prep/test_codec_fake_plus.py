import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
from jsonargparse import ArgumentParser

from hyperion.data_prep import CodecFakePlusDataPrep, DataPrep
from hyperion.utils import HyperDataset


def _write_wav(path: Path, sample_rate: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.zeros(sample_rate // 5, dtype=np.float32), sample_rate)


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    root = tmp_path / "corpus"
    cors = root / "CoRS"
    cosg = root / "CoSG"
    names = [
        "p225_001.wav",
        "p225_001_DAC24.wav",
        "p225_001_encodec_mel.wav",
        "p225_001_maskgct.wav",
        "p226_002.wav",
        "p226_002_xcodec_hubert_librispeech.wav",
        "p226_002_xcodec_hubert_general_audio.wav",
        "p226_002_maskgct.wav",
        "s5_004.wav",
        "p227_003.wav",
        "p227_003_DAC24.wav",
    ]
    for name in names:
        _write_wav(cors / name, 24000 if name == "p225_001_DAC24.wav" else 16000)
    (root / "CoRS_labels.txt").write_text(
        "\n".join(
            [
                "p225 p225_001.wav bonafide",
                "p225 p225_001_DAC24.wav spoof",
                "p226 p226_002.wav bonafide",
                "p226 p226_002_xcodec_hubert_libirispeech.wav spoof",
                "p226 p226_002_xocdec_hubert_general_audio.wav spoof",
                "s5 s5_004.wav bonafide",
                "p227 p227_003.wav bonafide",
                "p227 p227_003_DAC24.wav spoof",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    for filename in ("VALLE_1.wav", "VALLE_2.wav"):
        _write_wav(cosg / filename)
    (root / "CoSG_labels.txt").write_text(
        "VALLE VALLE_1 Real Real Real bonafide\n" "VALLE VALLE_2 Mvq None Time Spoof\n",
        encoding="utf-8",
    )
    return root


def _prepare(root: Path, output: Path, **kwargs) -> HyperDataset:
    prep = CodecFakePlusDataPrep(root, output, num_threads=2, **kwargs)
    prep.prepare()
    return HyperDataset.load(output, lazy=False)


def test_registry_cli_and_options(tmp_path: Path) -> None:
    assert DataPrep.registry["codec_fake_plus"] is CodecFakePlusDataPrep
    parser = ArgumentParser()
    CodecFakePlusDataPrep.add_class_args(parser)
    assert parser.get_defaults().components == ["cors", "maskgct_vctk", "cosg"]
    with pytest.raises(ValueError, match="components"):
        CodecFakePlusDataPrep(tmp_path, tmp_path / "bad", components=[])
    with pytest.raises(ValueError, match="evaluation-only"):
        CodecFakePlusDataPrep(
            tmp_path, tmp_path / "bad", subset="train", components=["cosg"]
        )


def test_labels_splits_aliases_and_native_bandwidth(
    corpus: Path, tmp_path: Path
) -> None:
    dataset = _prepare(corpus, tmp_path / "prepared", target_sample_freq=8000)
    segments = dataset.segments().df
    recordings = dataset.recordings().df
    assert (tmp_path / "prepared" / ".done").is_file()
    assert segments.loc["codec_fake_plus-vctk-p225_001", "speaker"] == "vctk-p225"
    assert segments.loc["codec_fake_plus-vctk-p225_001", "subset"] == "train"
    assert segments.loc["codec_fake_plus-vctk-p226_002", "subset"] == "dev"
    assert segments.loc["codec_fake_plus-vctk-s5_004", "speaker"] == "vctk-s5"
    assert segments.loc["codec_fake_plus-vctk-s5_004", "subset"] == "train"
    assert segments.loc["codec_fake_plus-vctk-p227_003", "subset"] == "eval"
    assert "codec_fake_plus-cors-p226_002_xcodec_hubert_librispeech" in segments.index
    assert "codec_fake_plus-cors-p226_002_xcodec_hubert_general_audio" in segments.index
    assert (
        segments.loc["codec_fake_plus-cors-p225_001_DAC24", "spoof_det"] == "bonafide"
    )
    assert (
        segments.loc["codec_fake_plus-cors-p225_001_DAC24", "original_spoof_det"]
        == "spoof"
    )
    assert pd.isna(
        segments.loc["codec_fake_plus-cors-p225_001_encodec_mel", "original_spoof_det"]
    )
    assert (
        segments.loc["codec_fake_plus-cors-p225_001_DAC24", "neural_codec_resynth"]
        == "Y"
    )
    assert (
        segments.loc["codec_fake_plus-cors-p225_001_encodec_mel", "neural_codec_type"]
        == "EnCodec"
    )
    assert (
        segments.loc[
            "codec_fake_plus-cors-p225_001_encodec_mel", "neural_codec_decoder_domain"
        ]
        == "unknown"
    )
    assert (
        segments.loc["codec_fake_plus-maskgct_vctk-p225_001_maskgct", "spoof_method"]
        == "TTS"
    )
    assert pd.isna(
        segments.loc["codec_fake_plus-maskgct_vctk-p225_001_maskgct", "speaker"]
    )
    assert (
        segments.loc[
            "codec_fake_plus-maskgct_vctk-p225_001_maskgct", "tts_vc_target_speaker"
        ]
        == "vctk-p225"
    )
    assert (
        segments.loc[
            "codec_fake_plus-maskgct_vctk-p225_001_maskgct", "neural_codec_resynth"
        ]
        == "N"
    )
    assert pd.isna(
        segments.loc[
            "codec_fake_plus-maskgct_vctk-p225_001_maskgct",
            "source_utterance_id",
        ]
    )
    assert segments.loc["codec_fake_plus-vctk-p225_001", "original_label"] == "bonafide"
    assert recordings.loc["codec_fake_plus-cors-p225_001_DAC24", "sample_freq"] == 24000
    assert (
        segments.loc["codec_fake_plus-cors-p225_001_DAC24", "original_bandwidth"]
        == 12000
    )
    assert (
        recordings.loc["codec_fake_plus-cors-p225_001_DAC24", "target_sample_freq"]
        == 8000
    )
    assert set(segments.loc[segments.component == "cosg", "speaker"].dropna()) == set()
    assert set(segments.loc[segments.component == "cosg", "language"]) == {"eng"}
    trials = dict(dataset.trials())
    assert "trials_neural_codec_resynth_eval_DAC24" in trials
    spoof_trial = trials["trials_spoof_det_eval"]
    spoof_labels = dict(zip(spoof_trial.seg_set, spoof_trial.tar[0]))
    assert spoof_labels == {
        "codec_fake_plus-cosg-VALLE_1": True,
        "codec_fake_plus-cosg-VALLE_2": False,
        "codec_fake_plus-cors-p227_003_DAC24": True,
        "codec_fake_plus-vctk-p227_003": True,
    }
    resynth_trial = trials["trials_neural_codec_resynth_eval"]
    resynth_labels = dict(zip(resynth_trial.seg_set, resynth_trial.tar[0]))
    assert resynth_labels == {
        "codec_fake_plus-cors-p227_003_DAC24": False,
        "codec_fake_plus-vctk-p227_003": True,
    }
    mask_trial = trials["trials_spoof_det_maskgct_vctk_dev"]
    assert set(mask_trial.seg_set) == {
        "codec_fake_plus-vctk-p226_002",
        "codec_fake_plus-maskgct_vctk-p226_002_maskgct",
    }


def test_component_selection_and_maskgct_comparison_pool(
    corpus: Path, tmp_path: Path
) -> None:
    dataset = _prepare(
        corpus, tmp_path / "mask", subset="train", components=["maskgct_vctk"]
    )
    segments = dataset.segments().df
    assert set(segments.component) == {"vctk_original", "maskgct_vctk"}
    assert set(segments.index) == {
        "codec_fake_plus-vctk-p225_001",
        "codec_fake_plus-maskgct_vctk-p225_001_maskgct",
    }
    with pytest.raises(ValueError, match="known speakers"):
        _prepare(corpus, tmp_path / "kaldi", components=["cosg"], use_kaldi_ids=True)


def test_cosg_ids_trials_and_taxonomy_none(corpus: Path, tmp_path: Path) -> None:
    dataset = _prepare(corpus, tmp_path / "cosg", subset="eval", components=["cosg"])
    segments = dataset.segments().df
    assert set(segments.index) == {
        "codec_fake_plus-cosg-VALLE_1",
        "codec_fake_plus-cosg-VALLE_2",
    }
    assert pd.isna(segments.loc["codec_fake_plus-cosg-VALLE_1", "neural_codec_type"])
    assert pd.isna(segments.loc["codec_fake_plus-cosg-VALLE_2", "spoof_method"])
    assert "spoof_method" not in dict(dataset.classes())
    assert (
        segments.loc["codec_fake_plus-cosg-VALLE_2", "neural_codec_auxiliary_objective"]
        == "none"
    )
    assert "trials_spoof_det_cosg_eval_VALLE" in dict(dataset.trials())


def test_clamtts_vocoder_and_hybrid_codec_classes(corpus: Path, tmp_path: Path) -> None:
    for name in ("CLAMTTS_1.wav", "CLAMTTS_2.wav"):
        _write_wav(corpus / "CoSG" / name)
    with (corpus / "CoSG_labels.txt").open("a", encoding="utf-8") as stream:
        stream.write("CLAMTTS CLAMTTS_1 Real Real Real bonafide\n")
        stream.write("CLAMTTS CLAMTTS_2 Mvq None Freq Spoof\n")
    _write_wav(corpus / "CoRS" / "p225_001_vocos_encodec_6.wav")
    with (corpus / "CoRS_labels.txt").open("a", encoding="utf-8") as stream:
        stream.write("p225 p225_001_vocos_encodec_6.wav spoof\n")

    dataset = _prepare(corpus, tmp_path / "out")
    segments = dataset.segments().df
    bona = segments.loc["codec_fake_plus-cosg-CLAMTTS_1"]
    spoof = segments.loc["codec_fake_plus-cosg-CLAMTTS_2"]
    assert bona.spoof_det == "bonafide"
    assert pd.isna(bona.neural_codec_type)
    assert pd.isna(bona.vocoder)
    assert pd.isna(bona.vocoder_resynth)
    assert spoof.spoof_det == "spoof"
    assert spoof.neural_codec_type == "Mel-VAE"
    assert spoof.vocoder == "BigVGAN"
    assert spoof.vocoder_resynth == "N"
    assert spoof.vocoder_used == "Y" and spoof.neural_codec_used == "Y"
    assert bona.vocoder_used == "N" and bona.neural_codec_used == "N"
    hybrid = segments.loc["codec_fake_plus-cors-p225_001_vocos_encodec_6"]
    assert hybrid.neural_codec_type == "Vocos"
    assert hybrid.codec == "vocos_encodec_6"
    assert hybrid.vocoder == "Vocos"
    mask = segments.loc["codec_fake_plus-maskgct_vctk-p225_001_maskgct"]
    assert mask.neural_codec_type == "DAC-Vocos"
    assert mask.vocoder_used == "Y" and mask.neural_codec_used == "Y"
    assert {"Vocos", "DAC-Vocos", "Mel-VAE"}.issubset(
        set(dict(dataset.classes())["neural_codec_type"].df.index)
    )
    assert set(dict(dataset.classes())["vocoder_resynth"].df.index) == {"N"}
    trial = dict(dataset.trials())["trials_spoof_det_cosg_eval_CLAMTTS"]
    assert dict(zip(trial.seg_set, trial.tar[0])) == {
        "codec_fake_plus-cosg-CLAMTTS_1": True,
        "codec_fake_plus-cosg-CLAMTTS_2": False,
    }


def test_missing_audio_is_filtered_before_inspection(
    corpus: Path, tmp_path: Path, caplog
) -> None:
    caplog.set_level(logging.INFO)
    with (corpus / "CoRS_labels.txt").open("a", encoding="utf-8") as stream:
        stream.write("p225 p225_099.wav bonafide\n")
    dataset = _prepare(
        corpus, tmp_path / "missing", subset="train", components=["cors"]
    )
    assert "codec_fake_plus-vctk-p225_099" not in dataset.segments().df.index
    assert "missing={'train/cors/original': 1}" in caplog.text


def test_malformed_protocol_has_path_and_line(corpus: Path, tmp_path: Path) -> None:
    with (corpus / "CoRS_labels.txt").open("a", encoding="utf-8") as stream:
        stream.write("too few\n")
    prep = CodecFakePlusDataPrep(corpus, tmp_path / "bad", components=["cors"])
    with pytest.raises(ValueError, match=r"CoRS_labels.txt:9"):
        prep.prepare()
