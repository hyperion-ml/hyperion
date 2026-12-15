from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
from jsonargparse import ArgumentParser

from hyperion.bin.prepare_data import DataPrep
from hyperion.data_prep import DFADDDataPrep
from hyperion.utils import HyperDataset

MODELS = {
    "GradTTS": ("DATASET_GradTTS", "_GradTTS"),
    "MatchaTTS": ("DATASET_MatchaTTS", "_matcha"),
    "NaturalSpeech2": ("DATASET_NaturalSpeech2", "_NaturalSpeech2"),
    "PflowTTS": ("DATASET_PflowTTS", "_pflow"),
    "StyleTTS2": ("DATASET_StyleTTS2", "_StyleTTS2"),
}
SPLITS = {"train": "train", "dev": "valid", "eval": "test"}


def _write_audio(path: Path, sample_rate: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.zeros(sample_rate // 10, dtype=np.float32), sample_rate)


@pytest.fixture
def dfadd_corpus(tmp_path: Path) -> Path:
    root = tmp_path / "DFADD"
    for subset, source_split in SPLITS.items():
        bona = (
            "s5_001" if subset == "train" else f"p22{6 if subset == 'dev' else 7}_001"
        )
        _write_audio(
            root / "DATASET_VCTK_BONAFIDE" / source_split / f"{bona}.wav", 24000
        )
        for model, (directory, suffix) in MODELS.items():
            attack = f"{bona.split('_')[0]}_002{suffix}"
            model_dir = root / directory
            _write_audio(model_dir / source_split / f"{attack}.flac")
            (model_dir / f"{source_split}.txt").parent.mkdir(
                parents=True, exist_ok=True
            )
            (model_dir / f"{source_split}.txt").open("a").write(
                f"{bona.split('_')[0]} {bona} - - bonafide\n"
                f"{attack.split('_')[0]} {attack} - - spoof\n"
            )
    return root


def _prepare(root: Path, output: Path, **kwargs):
    prep = DFADDDataPrep(root, output, num_threads=1, **kwargs)
    prep.prepare()
    return HyperDataset.load(output, lazy=False)


def test_dfadd_registered_and_cli_arguments() -> None:
    assert DataPrep.registry["dfadd"] is DFADDDataPrep
    parser = ArgumentParser()
    DFADDDataPrep.add_class_args(parser)
    args = parser.parse_args(
        [
            "--corpus-dir",
            "/tmp/in",
            "--output-dir",
            "/tmp/out",
            "--subset",
            "dev",
            "--tts-models",
            "GradTTS",
            "PflowTTS",
        ]
    )
    assert args.subset == "dev"
    assert args.tts_models == ["GradTTS", "PflowTTS"]


def test_dfadd_all_deduplicates_bonafide_and_writes_trials(
    dfadd_corpus: Path, tmp_path: Path
) -> None:
    output = tmp_path / "prepared"
    dataset = _prepare(dfadd_corpus, output, target_sample_freq=8000)
    segments = dataset.segments().df
    recordings = dataset.recordings().df
    assert len(segments) == 18
    assert len(recordings) == 18
    assert segments.index.is_unique
    assert segments.index.str.startswith("dfadd-").all()
    assert "original_speaker" not in segments
    assert set(segments.loc[segments.spoof_det == "bonafide", "speaker"]) == {
        "vctk-s5",
        "vctk-p226",
        "vctk-p227",
    }
    bona = segments.loc[segments.spoof_det == "bonafide"]
    spoof = segments.loc[segments.spoof_det == "spoof"]
    assert spoof.speaker.isna().all()
    assert set(spoof.tts_vc_target_speaker) == {"vctk-s5", "vctk-p226", "vctk-p227"}
    assert bona.tts_vc_target_speaker.isna().all()
    assert bona.vctk_segment.notna().all()
    assert set(bona.original_segment) == {"s5_001", "p226_001", "p227_001"}
    assert set(segments.loc[segments.spoof_det == "spoof", "original_segment"]) == {
        "s5_002_GradTTS",
        "s5_002_matcha",
        "s5_002_NaturalSpeech2",
        "s5_002_pflow",
        "s5_002_StyleTTS2",
        "p226_002_GradTTS",
        "p226_002_matcha",
        "p226_002_NaturalSpeech2",
        "p226_002_pflow",
        "p226_002_StyleTTS2",
        "p227_002_GradTTS",
        "p227_002_matcha",
        "p227_002_NaturalSpeech2",
        "p227_002_pflow",
        "p227_002_StyleTTS2",
    }
    assert segments.loc[segments.spoof_det == "spoof", "vctk_segment"].isna().all()
    assert segments.loc[segments.spoof_det == "spoof", "spoof_method"].eq("TTS").all()
    assert (
        segments.loc[segments.spoof_system == "dfadd-GradTTS", "acoustic_system"]
        .eq("Grad-TTS")
        .all()
    )
    assert segments.loc[segments.spoof_det == "bonafide", "spoof_method"].isna().all()
    assert segments.loc[segments.spoof_det == "spoof", "spoof_access"].eq("LA").all()
    natural = segments.acoustic_system.eq("NaturalSpeech2").fillna(False)
    assert segments.loc[natural, "neural_codec_type"].eq("HiFi-Codec").all()
    assert segments.loc[~natural, "neural_codec_type"].isna().all()
    assert segments.neural_codec_resynth.eq("N").all()
    assert bona[["vocoder_used", "neural_codec_used"]].eq("N").all().all()
    assert segments.loc[natural, "neural_codec_used"].eq("Y").all()
    assert segments.loc[natural, "vocoder_used"].isna().all()
    noncodec_tts = segments.spoof_det.eq("spoof") & ~natural
    assert segments.loc[noncodec_tts, "vocoder_used"].eq("Y").all()
    assert segments.loc[noncodec_tts, "neural_codec_used"].eq("N").all()
    assert set(dict(dataset.classes())["neural_codec_type"].df.index) == {"HiFi-Codec"}
    assert set(segments.loc[segments.spoof_det == "spoof", "spoof_system"]) == {
        f"dfadd-{model}" for model in MODELS
    }
    spoof_vocoders = segments.loc[segments.spoof_det == "spoof", "vocoder"]
    assert set(spoof_vocoders.dropna()) == {"HiFi-GAN"}
    assert spoof_vocoders.isna().any()
    assert set(dict(dataset.classes())["vocoder"].df.index) == {"HiFi-GAN"}
    assert (
        segments.loc[segments.spoof_det == "bonafide", "original_bandwidth"]
        .eq(12000)
        .all()
    )
    assert (
        segments.loc[segments.spoof_det == "spoof", "original_bandwidth"].eq(8000).all()
    )
    assert recordings.target_sample_freq.eq(8000).all()
    assert set(segments.dataset) == set(segments.corpusid) == {"dfadd"}
    spoof_classes = pd.read_csv(output / "spoof_det.csv").sort_values("class_idx")
    assert spoof_classes.id.tolist() == ["bonafide", "spoof"]
    assert spoof_classes.class_idx.tolist() == [0, 1]
    trials = dict(dataset.trials())
    assert set(trials) == {
        f"trials_spoof_det_{split}{suffix}"
        for split in ("dev", "eval")
        for suffix in ("", *(f"_{model}" for model in MODELS))
    }
    for split in ("dev", "eval"):
        split_segments = segments.loc[segments.subset == split]
        key = trials[f"trials_spoof_det_{split}"]
        assert set(key.seg_set) == set(split_segments.index)
        targets = split_segments.loc[key.seg_set, "spoof_det"].eq("bonafide").to_numpy()
        np.testing.assert_array_equal(key.tar[0], targets)
        np.testing.assert_array_equal(key.non[0], ~targets)
        for model in MODELS:
            key = trials[f"trials_spoof_det_{split}_{model}"]
            expected_ids = set(
                split_segments.index[
                    (split_segments.spoof_det == "bonafide")
                    | (split_segments.spoof_system == f"dfadd-{model}")
                ]
            )
            assert set(key.seg_set) == expected_ids
            model_targets = (
                split_segments.loc[key.seg_set, "spoof_det"].eq("bonafide").to_numpy()
            )
            np.testing.assert_array_equal(key.tar[0], model_targets)
            np.testing.assert_array_equal(key.non[0], ~model_targets)
    assert (output / ".done").is_file()


def test_dfadd_selected_model_has_stable_ids_and_model_trial(
    dfadd_corpus: Path, tmp_path: Path
) -> None:
    one = _prepare(dfadd_corpus, tmp_path / "one", subset="dev", tts_models=["GradTTS"])
    several = _prepare(
        dfadd_corpus,
        tmp_path / "several",
        subset="dev",
        tts_models=["PflowTTS", "GradTTS", "GradTTS"],
    )
    one_ids = set(one.segments().df.index)
    several_segments = several.segments().df
    assert one_ids.issubset(set(several_segments.index))
    assert one_ids == set(
        several_segments.index[several_segments.spoof_det == "bonafide"]
    ) | {"dfadd-p226_002_GradTTS"}
    assert len(one_ids) == 2
    assert set(
        several_segments.index[several_segments.spoof_system == "dfadd-GradTTS"]
    ) == {"dfadd-p226_002_GradTTS"}
    assert "dfadd-p226_001" in several_segments.index
    assert "trials_spoof_det_dev_PflowTTS" in dict(several.trials())
    kaldi = _prepare(
        dfadd_corpus,
        tmp_path / "kaldi",
        subset="dev",
        tts_models=["GradTTS"],
        use_kaldi_ids=True,
    )
    assert set(kaldi.segments().df.index) == {
        "vctk-p226-dfadd-p226_001",
        "vctk-p226-dfadd-p226_002_GradTTS",
    }


def test_dfadd_missing_protocol_audio_is_dropped_before_inspection(
    dfadd_corpus: Path, tmp_path: Path, caplog
) -> None:
    missing = dfadd_corpus / "DATASET_GradTTS" / "train" / "s5_999_GradTTS.flac"
    with (dfadd_corpus / "DATASET_GradTTS" / "train.txt").open("a") as stream:
        stream.write("s5 s5_999_GradTTS - - spoof\n")
    dataset = _prepare(
        dfadd_corpus, tmp_path / "prepared", subset="train", tts_models=["GradTTS"]
    )
    assert "dfadd-s5_999_GradTTS" not in dataset.segments().df.index
    assert "unique missing DFADD files" in caplog.text
    assert not missing.exists()
    assert not dict(dataset.trials())


def test_dfadd_eval_subset_has_stable_ids(dfadd_corpus: Path, tmp_path: Path) -> None:
    dataset = _prepare(
        dfadd_corpus, tmp_path / "eval", subset="eval", tts_models=["StyleTTS2"]
    )
    segments = dataset.segments().df
    assert len(segments) == 2
    assert set(segments.subset) == {"eval"}
    assert set(segments.index) == {"dfadd-p227_001", "dfadd-p227_002_StyleTTS2"}
    assert set(dict(dataset.trials())) == {
        "trials_spoof_det_eval",
        "trials_spoof_det_eval_StyleTTS2",
    }


def test_dfadd_rejects_malformed_protocol_and_unknown_models(
    dfadd_corpus: Path, tmp_path: Path
) -> None:
    protocol = dfadd_corpus / "DATASET_GradTTS" / "train.txt"
    with protocol.open("a") as stream:
        stream.write("bad line\n")
    prep = DFADDDataPrep(
        dfadd_corpus, tmp_path / "bad", subset="train", tts_models=["GradTTS"]
    )
    with pytest.raises(ValueError, match=r"train.txt:\d+: expected five fields"):
        prep.prepare()
    assert not (tmp_path / "bad" / ".done").exists()
    with pytest.raises(ValueError, match="Unknown DFADD TTS models"):
        DFADDDataPrep(dfadd_corpus, tmp_path / "unknown", tts_models=["unknown"])
