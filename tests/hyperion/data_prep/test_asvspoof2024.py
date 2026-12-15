"""Public-release protocol, codec, and SASV regression tests."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
from jsonargparse import ArgumentParser

from hyperion.data_prep import ASVSpoof2024DataPrep
from hyperion.data_prep.data_prep import DataPrep
from hyperion.utils import HyperDataset, SparseTrialKey

CODECS = """ID,CODEC,CODEC_Q,Bitrate(kbps)
C1,opus_wb,1,6
C2,arm_wb,1,6.6
C3,speex_wb,1,5.75
C4,encodec_wb,1,1.5
C4,encodec_wb,2,3
C5,mp3_wb,1,45-85
C5,mp3_wb,2,80-120
C6,m4a_wb,1,16
C7,mp3_encodec_wb,2,See combination below
C8,opus_nb,1,4
C9,arm_nb,1,4.75
C10,speex_nb,1,3.95
C11,RN8P_bluetooth ,4,-
,,,
C7 CODEC_Q,MP3 quality,encodec quality,
2,1,2,
2,2,1,
"""
TRAIN = """T_0001 T_100 M - - - AC3 A05 spoof -
T_0002 T_200 F - - - - bonafide bonafide -
"""
DEV = """D_0001 D_100 F - - - AC1 A11 spoof -
D_0001 D_200 F - - - - bonafide bonafide -
D_0002 D_300 M - - - - bonafide bonafide -
D_0001 D_0000402781 F - - - AC1 A11 spoof -
"""
EVAL = """E_0001 E_100 M - 0 - AC2 A25 spoof -
E_0001 E_200 M - 0 - - bonafide bonafide -
E_0002 E_300 F - 0 - - bonafide bonafide -
E_0001 E_101 M C04 2 E_100 AC2 A25 spoof -
E_0001 E_201 M C04 1 E_200 - bonafide bonafide -
E_0001 E_202 M C07 2 E_200 - bonafide bonafide -
E_0001 E_203 M C08 1 E_200 - bonafide bonafide -
E_0001 E_104 M C11 4 E_100 AC2 A25 spoof -
E_0001 E_204 M C05 2 E_200 - bonafide bonafide -
E_0001 E_105 M C01 1 E_100 AC2 A25 spoof -
"""


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    root = tmp_path / "asvspoof"
    protocols = root / "ASVspoof5_protocols"
    protocols.mkdir(parents=True)
    (protocols / "ASVspoof5.codec.config.csv").write_text(CODECS)
    for split, text, audio_dir in (
        ("train", TRAIN, "flac_T"),
        ("dev", DEV, "flac_D"),
        ("eval", EVAL, "flac_E_eval"),
    ):
        filename = (
            "ASVspoof5.train.tsv"
            if split == "train"
            else f"ASVspoof5.{split}.track_1.tsv"
        )
        # Exercise both spaces and tabs, BOM, and blank lines.
        (protocols / filename).write_text(
            "\ufeff\n" + text.replace(" ", " \t "), encoding="utf-8"
        )
        for line in text.splitlines():
            basename = line.split()[1]
            path = root / audio_dir / f"{basename}.flac"
            path.parent.mkdir(parents=True, exist_ok=True)
            if basename == "D_0000402781":
                path.write_bytes(b"")
            else:
                sf.write(path, np.zeros(1600, dtype=np.float32), 16000)
        if split == "train":
            continue
        prefix, gender = ("D", "F") if split == "dev" else ("E", "M")
        enroll = f"{prefix}_0001 {prefix}_A0001,{prefix}_A0002\n"
        (protocols / f"ASVspoof5.{split}.track_2.enroll.tsv").write_text(enroll)
        for name in (f"{prefix}_A0001", f"{prefix}_A0002"):
            sf.write(
                root / audio_dir / f"{name}.flac",
                np.zeros(1600, dtype=np.float32),
                16000,
            )
        trials = (
            f"{prefix}_0001 {prefix}_100 {gender} {'A11' if split == 'dev' else 'A25'} spoof\n"
            f"{prefix}_0001 {prefix}_200 {gender} bonafide target\n"
            f"{prefix}_0001 {prefix}_300 {gender} bonafide nontarget\n"
        )
        if split == "dev":
            trials += "D_0001 D_0000402781 F A11 spoof\n"
        (protocols / f"ASVspoof5.{split}.track_2.trial.tsv").write_text(trials)
    return root


def prepare(root: Path, output: Path, subset: str, **kwargs) -> HyperDataset:
    ASVSpoof2024DataPrep(root, subset, output, num_threads=2, **kwargs).prepare()
    return HyperDataset.load(output, lazy=False, sparse_trials=True)


def test_registration_and_public_cli(tmp_path: Path) -> None:
    assert DataPrep.registry["asvspoof2024"] is ASVSpoof2024DataPrep
    parser = ArgumentParser()
    ASVSpoof2024DataPrep.add_class_args(parser)
    args = parser.parse_args(
        ["--corpus-dir", "/tmp/in", "--output-dir", "/tmp/out", "--subset", "eval"]
    )
    assert args.protocol_dir is None
    for subset in ("progress", "progress_enroll", "unknown"):
        with pytest.raises(ValueError, match="subset"):
            ASVSpoof2024DataPrep(tmp_path, subset, tmp_path / "out")
    with pytest.raises(ValueError, match="num_threads"):
        ASVSpoof2024DataPrep(tmp_path, "train", tmp_path / "out", num_threads=0)


def test_train_preserves_columns_and_corrects_attack_metadata(
    corpus: Path, tmp_path: Path
) -> None:
    ds = prepare(corpus, tmp_path / "train", "train", target_sample_freq=8000)
    segments = ds.segments().df
    assert segments.loc["T_100", "spoof_system"] == "asvspoof2024-A05"
    assert "asvspoof2024-A05" in dict(ds.classes())["spoof_system"].df.index
    assert segments.loc["T_100", "spoof_method"] == "TTS"  # formerly incorrect VC
    assert segments.loc["T_100", "vocoder_model"] == "HiFi-GAN"
    assert segments.loc["T_100", "waveform_generator_type"] == "gan"
    assert segments.loc["T_100", "acoustic_system"] == "Grad-TTS"
    assert segments.loc["T_100", "vocoder_used"] == "Y"
    assert segments.neural_codec_used.eq("N").all()
    assert segments.loc["T_100", "asvspoof_speaker"] == "ASVSpoof2024-T_0001"
    assert "tts_vc_target_speaker" not in segments
    assert segments.loc["T_100", "attack_adapt_condition"] == "AC3"
    assert segments.original_bandwidth.eq(8000).all()
    assert ds.recordings().df.target_sample_freq.eq(8000).all()
    assert ds.recordings().df.sample_freq.eq(16000).all()
    assert segments.duration.eq(0.1).all()
    assert segments.language.eq("eng").all()
    assert "codec" not in segments
    assert "neural_codec_type" not in segments
    assert segments.neural_codec_resynth.eq("N").all()
    assert not segments.isna().all(axis=0).any()
    for column in (
        "waveform_generator_type",
        "spoof_method",
        "spoof_access",
        "spoof_system",
        "vocoder_model",
        "acoustic_system",
    ):
        assert pd.isna(segments.loc["T_200", column])
    assert dict(ds.trials()) == {}
    assert (tmp_path / "train" / ".done").is_file()


def test_eval_codecs_direct_fields_and_labeled_keys(
    corpus: Path, tmp_path: Path
) -> None:
    ds = prepare(corpus, tmp_path / "eval", "eval")
    seg = ds.segments().df
    assert seg.loc["E_101", "codec_name"] == "encodec_wb"
    assert seg.loc["E_101", "codec"] == "asvspoof2024-C04"
    assert seg.loc["E_101", "codec_config"] == "asvspoof2024-C04-q2"
    assert seg.loc["E_101", "codec_quality"] == 2
    assert seg.loc["E_101", "codec_bitrate_min_kbps"] == 3
    assert seg.loc["E_201", "codec_bitrate_min_kbps"] == 1.5
    assert seg.loc["E_101", "codec_seed"] == "E_100"
    assert seg.loc["E_101", "spoof_det"] == "spoof"
    assert seg.loc["E_201", "spoof_det"] == "bonafide"
    assert seg.loc["E_202", "neural_codec_resynth"] == "Y"
    assert seg.loc["E_202", "neural_codec_type"] == "EnCodec"
    assert seg.loc["E_101", "neural_codec_type"] == "EnCodec"
    assert seg.loc["E_101", "neural_codec_used"] == "Y"
    assert seg.loc["E_201", "neural_codec_used"] == "Y"
    assert seg.loc["E_201", "vocoder_used"] == "N"
    assert seg.loc["E_100", "neural_codec_used"] == "N"
    assert set(dict(ds.classes())["neural_codec_type"].df.index) == {"EnCodec"}
    assert json.loads(seg.loc["E_202", "codec_component_quality_candidates"]) == [
        [1, 2],
        [2, 1],
    ]
    assert pd.isna(seg.loc["E_202", "codec_bitrate_min_kbps"])
    assert seg.loc["E_203", "original_bandwidth"] == 4000
    assert seg.loc["E_104", "original_bandwidth"] == 4000
    assert ds.recordings().df.loc["E_203", "sample_freq"] == 16000
    assert seg.loc["E_104", "codec_name"] == "RN8P_bluetooth"
    assert pd.isna(seg.loc["E_104", "codec_bitrate_min_kbps"])
    assert seg.loc["E_204", "codec_bitrate_min_kbps"] == 80
    assert seg.loc["E_204", "codec_bitrate_max_kbps"] == 120
    assert seg.loc["E_100", "original_bandwidth"] == 8000
    assert pd.isna(seg.loc["E_100", "codec_quality"])
    assert "file" not in seg and "reserved" not in seg
    trials = dict(ds.trials())
    assert set(trials) == {"trials_track1", "trials_track2"}
    key = trials["trials_track2"]
    assert isinstance(key, SparseTrialKey)
    assert (key.tar.nnz, key.non.nnz, key.spoof.nnz) == (1, 1, 1)
    assert seg.loc["E_300", "asvspoof_speaker"] == "ASVSpoof2024-E_0002"
    assert seg.loc["E_300", "gender"] == "f"  # target gender is M in Track 2
    cm = trials["trials_track1"]
    np.testing.assert_array_equal(
        cm.tar.toarray()[0], seg.loc[cm.seg_set, "spoof_det"].eq("bonafide")
    )
    classes = dict(ds.classes())
    assert (
        classes["codec_config"].df.loc["asvspoof2024-C04-q2", "codec_bitrate_min_kbps"]
        == 3
    )
    assert (
        classes["codec"].df.loc["asvspoof2024-C11", "codec_name"] == "calling_pipeline"
    )
    assert all(not c.df.id.isna().any() for c in classes.values())


def test_dev_excludes_known_bad_from_audio_and_both_keys(
    corpus: Path, tmp_path: Path, caplog
) -> None:
    ds = prepare(corpus, tmp_path / "dev", "dev")
    assert "D_0000402781" not in ds.segments().index
    assert ds.segments().df.loc["D_100", "vocoder_model"] == "WaveGrad"
    assert ds.segments().df.loc["D_100", "waveform_generator_type"] == "diffusion"
    assert "Removing 1 SASV trials" in caplog.text
    for _, key in ds.trials():
        assert "D_0000402781" not in key.seg_set


@pytest.mark.parametrize("split", ["dev", "eval"])
@pytest.mark.parametrize("kaldi", [False, True])
def test_enrollment_ids_metadata_and_trial_alignment(
    corpus: Path, tmp_path: Path, split: str, kaldi: bool
) -> None:
    ds = prepare(corpus, tmp_path / "enroll", f"{split}_enroll", use_kaldi_ids=kaldi)
    seg = ds.segments().df
    assert len(seg) == 2
    assert seg.original_bandwidth.eq(8000).all()
    assert "codec" not in seg and "waveform_generator_type" not in seg
    assert seg.neural_codec_resynth.eq("N").all()
    assert not seg.isna().all(axis=0).any()
    assert seg.spoof_det.eq("bonafide").all()
    mapping = dict(ds.enrollments())["enroll"].df
    assert set(mapping.segmentid) == set(seg.index) == set(ds.recordings().index)
    prefix = "D" if split == "dev" else "E"
    assert set(mapping.id) == {f"{prefix}_0001"}
    expected = (
        f"ASVSpoof2024-{prefix}_0001-{prefix}_A0001"
        if kaldi
        else f"ASVSpoof2024-{prefix}_A0001"
    )
    assert expected in seg.index
    tests = prepare(corpus, tmp_path / "tests", split, use_kaldi_ids=kaldi)
    key = dict(tests.trials())["trials_track2"]
    assert set(key.model_set) == set(mapping.id)
    assert set(key.seg_set).issubset(tests.segments().index)


def test_concatenating_restores_columns_absent_from_train(
    corpus: Path, tmp_path: Path
) -> None:
    train = prepare(corpus, tmp_path / "train", "train").segments()
    evaluation = prepare(corpus, tmp_path / "eval", "eval").segments()
    combined = type(train).cat([train, evaluation]).df
    assert "codec_name" not in train.df
    assert combined.loc[train.index, "codec_name"].isna().all()
    assert combined.loc["E_101", "codec_name"] == "encodec_wb"
    assert combined.loc["T_100", "vocoder_model"] == "HiFi-GAN"


def test_codec_typo_normalization_and_all_narrowband_conditions(
    corpus: Path, tmp_path: Path
) -> None:
    prep = ASVSpoof2024DataPrep(corpus, "eval", tmp_path / "out")
    configs = prep._read_codecs()
    assert configs.loc["C02-q1", "codec_name"] == "amr_wb"
    assert configs.loc["C02-q1", "codec_name_raw"] == "arm_wb"
    path = prep.protocol_dir / "ASVspoof5.eval.track_1.tsv"
    with path.open("a") as stream:
        for codec in ("C09", "C10"):
            stream.write(
                f"E_0001 E_40{codec[-1]} M {codec} 1 E_200 - bonafide bonafide -\n"
            )
    meta = prep._get_metadata()
    assert (
        meta.loc[
            meta.codec.isin([f"asvspoof2024-C{x:02}" for x in range(8, 12)]),
            "original_bandwidth",
        ]
        .eq(4000)
        .all()
    )


@pytest.mark.parametrize(
    "attack,method,waveform_type,waveform,base,adversarial",
    [
        ("A01", "TTS", "gan", "HiFi-GAN", None, None),
        ("A06", "TTS", "gan", "HiFi-GAN", None, None),
        ("A11", "TTS", "diffusion", "WaveGrad", None, None),
        ("A12", "TTS", "waveform_concatenation", "waveform_concatenation", None, None),
        ("A13", "VC", "flow", "WaveGlow", None, None),
        ("A15", "VC", "autoregressive", "WaveNet", None, None),
        ("A16", "VC", "gan", "HiFi-GAN", None, None),
        ("A17", "TTS", "gan", "HiFi-GAN", None, None),
        ("A28", "TTS", "gan", "HiFi-GAN", None, None),
        ("A29", "TTS", "gan", "HiFi-GAN", None, None),
        ("A19", "TTS", "waveform_concatenation", "waveform_concatenation", None, None),
        (
            "A20",
            "TTS",
            "waveform_concatenation",
            "waveform_concatenation",
            "A12",
            "Malafide",
        ),
        ("A27", "VC", "gan", "HiFi-GAN", "A26", "Malacopula"),
        ("A30", "TTS", "gan", "HiFi-GAN", "A17", "Malafide+Malacopula"),
        ("A31", "TTS", "gan", "BigVGAN", "A22", "Malacopula"),
        ("A32", "VC", "gan", "HiFi-GAN", "A25", "Malacopula"),
    ],
)
def test_correct_attack_table(
    corpus: Path,
    tmp_path: Path,
    attack,
    method,
    waveform_type,
    waveform,
    base,
    adversarial,
) -> None:
    path = corpus / "ASVspoof5_protocols/ASVspoof5.train.tsv"
    path.write_text(f"T_0001 T_100 M - - - AC3 {attack} spoof -\n")
    row = (
        ASVSpoof2024DataPrep(corpus, "train", tmp_path / "out")
        ._get_metadata()
        .loc["T_100"]
    )
    assert row.spoof_method == method and row.vocoder_model == waveform
    expected_vocoder = {
        "waveform_concatenation": None,
        "HiFi-GAN v2": "HiFi-GAN-v2",
    }.get(waveform, waveform)
    assert (
        pd.isna(row.vocoder)
        if expected_vocoder is None
        else row.vocoder == expected_vocoder
    )
    assert row.spoof_system == f"asvspoof2024-{attack}"
    assert row.waveform_generator_type == waveform_type
    if attack == "A29":
        assert row.acoustic_system == "XTTS-v2"
    assert row.vocoder_resynth == "N"
    assert (
        pd.isna(row.base_spoof_system)
        if base is None
        else row.base_spoof_system == f"asvspoof2024-{base}"
    )
    assert (
        pd.isna(row.adversarial_method)
        if adversarial is None
        else row.adversarial_method == adversarial
    )


@pytest.mark.parametrize(
    "replacement,match",
    [
        ("T_0001 T_100 M - - - AC3 A05 spoof", "10"),
        ("T_0001 ../escape M - - - AC3 A05 spoof -", "invalid IDs"),
        ("T_0001 T_100 M - - - AC3 A99 spoof -", "unknown spoof"),
        ("T_0001 T_100 M - - - AC9 A05 spoof -", "adaptation"),
        ("T_0001 T_100 M - - - AC3 A05 spoof populated", "reserved"),
        (TRAIN + TRAIN, "duplicate"),
    ],
)
def test_malformed_metadata(
    corpus: Path, tmp_path: Path, replacement: str, match: str
) -> None:
    (corpus / "ASVspoof5_protocols/ASVspoof5.train.tsv").write_text(replacement)
    with pytest.raises(ValueError, match=match):
        ASVSpoof2024DataPrep(corpus, "train", tmp_path / "out")._get_metadata()


@pytest.mark.parametrize(
    "change,match",
    [
        (("C04 2 E_100", "C04 9 E_100"), "undefined codec"),
        (("C04 2 E_100", "C04 2 E_999"), "unknown recordings"),
        (("C04 2 E_100", "C04 2 E_200"), "matching uncompressed"),
    ],
)
def test_bad_codec_links(corpus: Path, tmp_path: Path, change, match) -> None:
    path = corpus / "ASVspoof5_protocols/ASVspoof5.eval.track_1.tsv"
    path.write_text(EVAL.replace(*change))
    with pytest.raises(ValueError, match=match):
        ASVSpoof2024DataPrep(corpus, "eval", tmp_path / "out")._get_metadata()


def test_duplicate_codec_and_incomplete_c7(corpus: Path, tmp_path: Path) -> None:
    path = corpus / "ASVspoof5_protocols/ASVspoof5.codec.config.csv"
    prep = ASVSpoof2024DataPrep(corpus, "eval", tmp_path / "out")
    path.write_text(CODECS.replace("C2,arm_wb,1,6.6", "C1,opus_wb,1,6"))
    with pytest.raises(ValueError, match="duplicate codec"):
        prep._read_codecs()
    path.write_text(CODECS.replace("2,1,2,", "3,1,2,").replace("2,2,1,", "3,2,1,"))
    with pytest.raises(ValueError, match="no component quality"):
        prep._read_codecs()


def test_missing_audio_and_override(corpus: Path, tmp_path: Path, caplog) -> None:
    (corpus / "flac_E_eval/E_300.flac").unlink()
    custom = tmp_path / "custom_protocols"
    (corpus / "ASVspoof5_protocols").rename(custom)
    ds = prepare(corpus, tmp_path / "out", "eval", protocol_dir=custom)
    assert "E_300" not in ds.segments().index
    assert "Removing 1 SASV trials" in caplog.text
    assert dict(ds.trials())["trials_track2"].non.nnz == 0


def test_all_enrollment_audio_missing_fails(corpus: Path, tmp_path: Path) -> None:
    for path in (corpus / "flac_D").glob("D_A*.flac"):
        path.unlink()
    with pytest.raises(ValueError, match="No usable"):
        prepare(corpus, tmp_path / "out", "dev_enroll")


@pytest.mark.parametrize(
    "trial,match",
    [
        ("E_0001 E_999 M bonafide target\n", "unknown test recording"),
        ("E_0001 E_200 M bonafide nontarget\n", "speaker disagreement"),
        ("E_0001 E_100 M A25 target\n", "binary labels disagree"),
        ("E_0001 E_200 F bonafide target\n", "target gender"),
        ("E_9999 E_200 M bonafide target\n", "unknown enrollment"),
        ("E_0001 E_200 M bonafide target\n" * 2, "duplicate SASV trial"),
    ],
)
def test_invalid_sasv_protocol(
    corpus: Path, tmp_path: Path, trial: str, match: str
) -> None:
    prep = ASVSpoof2024DataPrep(corpus, "eval", tmp_path / "out")
    (prep.protocol_dir / "ASVspoof5.eval.track_2.trial.tsv").write_text(trial)
    metadata = prep._get_metadata()
    retained = metadata.copy()
    retained["id"] = prep._make_ids(retained)
    with pytest.raises(ValueError, match=match):
        prep._make_sv_key(metadata, retained)
