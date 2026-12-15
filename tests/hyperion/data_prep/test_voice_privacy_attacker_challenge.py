"""VoicePrivacy split membership, component evidence and official trial semantics."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
from jsonargparse import ArgumentParser

from hyperion.data_prep import DataPrep, VoicePrivacyAttackerChallengeDataPrep
from hyperion.utils import HyperDataset

Prep = VoicePrivacyAttackerChallengeDataPrep
SYSTEMS = ("original", "B3", "B4", "B5", "T8-5", "T10-2", "T12-5", "T25-1")


def _directory(root: Path, system: str, split: str, role: str) -> Path:
    if split == "train":
        name = "libri360_anon_B4" if system == "B4" else f"train-clean-360_{system}"
    else:
        name = f"libri_{'dev' if split == 'dev' else 'test'}_{role}"
        if system != "original":
            suffix = (
                "T5-1"
                if (system, split, role) == ("T25-1", "dev", "enrolls")
                else system
            )
            name += f"_{suffix}"
    return root / ("dev_test_orig" if system == "original" else f"{system}/data") / name


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    root = tmp_path / "corpus"
    for system in SYSTEMS:
        for split in ("train", "dev", "eval"):
            if system == "original" and split == "train":
                continue
            speakers = (
                ["9", "10"]
                if split == "train"
                else [
                    str(i)
                    for i in range(
                        1 if split == "dev" else 5, 5 if split == "dev" else 9
                    )
                ]
            )
            roles = (
                ["train"] if split == "train" else ["enrolls", "trials_f", "trials_m"]
            )
            for role in roles:
                directory = _directory(root, system, split, role)
                directory.mkdir(parents=True)
                included = (
                    speakers
                    if role in ("train", "enrolls")
                    else speakers[:2] if role == "trials_f" else speakers[2:]
                )
                number = "0001" if role in ("train", "enrolls") else "0002"
                ids = [f"{speaker}-{speaker}0-{number}" for speaker in included]
                if system != "B4":
                    (directory / "utt2spk").write_text(
                        "".join(
                            f"{uid} {speaker}\n" for uid, speaker in zip(ids, included)
                        )
                    )
                    (directory / "text").write_text(
                        "".join(f"{uid} ORIGINAL READ SPEECH\n" for uid in ids)
                    )
                    (directory / "spk2gender").write_text(
                        "".join(
                            f"{speaker} {'f' if speaker in speakers[:2] else 'm'}\n"
                            for speaker in included
                        )
                    )
                    # Release copies of source durations must not control output.
                    (directory / "utt2dur").write_text(
                        "".join(f"{uid} 999\n" for uid in ids)
                    )
                    if role == "enrolls":
                        (directory / "enrolls").write_text("\n".join(ids) + "\n")
                    elif role.startswith("trials_"):
                        lines = []
                        for source, uid in zip(included, ids):
                            for model in included:
                                label = "target" if source == model else "nontarget"
                                lines.append(f"{model} {uid} {label}\n")
                        (directory / "trials").write_text("".join(lines))
                if system == "original":
                    wav_root = (
                        root
                        / "dev_test_orig"
                        / ("libri_dev" if split == "dev" else "libri_test")
                        / "wav"
                    )
                else:
                    wav_root = directory / "wav"
                for uid in ids:
                    path = (
                        wav_root / uid / f"{uid}.wav"
                        if system == "original" and split == "dev"
                        else wav_root / f"{uid}.wav"
                    )
                    path.parent.mkdir(parents=True, exist_ok=True)
                    sf.write(path, np.zeros(320, dtype=np.float32), 16000)
    # A waveform outside the challenge test selection must not enter the output.
    sf.write(
        root / "dev_test_orig/libri_test/wav/999-9990-0001.wav", np.zeros(160), 16000
    )
    return root


def _prepare(corpus: Path, output: Path, **kwargs) -> HyperDataset:
    Prep(corpus, output, num_threads=2, **kwargs).prepare()
    return HyperDataset.load(output, lazy=False)


def test_registry_and_cli() -> None:
    assert DataPrep.registry["voice_privacy_attacker_challenge"] is Prep
    parser = ArgumentParser()
    Prep.add_class_args(parser)
    args = parser.parse_args(
        [
            "--corpus-dir",
            "/tmp/input",
            "--output-dir",
            "/tmp/output",
            "--subset",
            "dev_enroll",
            "--systems",
            "original",
            "B4",
        ]
    )
    assert args.systems == ["original", "B4"]
    assert args.subset == "dev_enroll"


@pytest.mark.parametrize(
    "subset,expected",
    [
        ("train", 14),
        ("dev", 32),
        ("eval", 32),
        ("dev_enroll", 32),
        ("eval_enroll", 32),
        ("all", 142),
    ],
)
def test_all_selections_round_trip(
    corpus: Path, tmp_path: Path, subset: str, expected: int
) -> None:
    output = tmp_path / "prepared"
    dataset = _prepare(corpus, output, subset=subset, target_sample_freq=8000)
    segments = dataset.segments().df
    recordings = dataset.recordings().df
    assert len(segments) == len(recordings) == expected
    assert segments.index.is_unique
    assert segments.index.equals(recordings.index)
    assert set(segments.language) == {"eng"}
    assert set(segments.corpusid) == {"librivox"}
    assert segments.duration.eq(0.02).all()
    assert segments.original_bandwidth.eq(8000).all()
    assert recordings.target_sample_freq.eq(8000).all()
    assert not segments.original_segment.eq("999-9990-0001").any()
    assert not (segments.condition.eq("original") & segments.subset.eq("train")).any()
    assert segments.tts_vc_target_speaker.isna().all()
    assert segments.deepfake_model.isna().all()
    assert "deepfake_model" not in dataset.classes_keys()
    assert "original_spoof_det" not in segments
    assert segments.vocoder_resynth.eq("N").all()
    assert segments.neural_codec_resynth.eq("N").all()
    assert (output / ".done").is_file()


def test_generation_metadata_and_source_identities(
    corpus: Path, tmp_path: Path
) -> None:
    dataset = _prepare(corpus, tmp_path / "prepared", subset="dev")
    segments = dataset.segments().df
    expected = {
        "original": ("N", "N", None, None, None),
        "B3": ("Y", "N", "ToucanTTS", "HiFi-GAN", None),
        "B4": ("N", "Y", "Bark", None, "EnCodec"),
        "B5": ("Y", "N", "VQ-BN-VC", "HiFi-GAN", None),
        "T8-5": ("Y", "N", None, "HiFi-GAN", None),
        "T10-2": ("N", "Y", "NPU-NTU-VP2024", None, None),
        "T12-5": ("Y", "N", "VQ-BN-VC", "HiFi-GAN", None),
        "T25-1": ("Y", "N", "VQ-BN-GST-VC", "HiFi-GAN", None),
    }
    for system, values in expected.items():
        rows = segments.loc[segments.condition.eq(system)]
        for column, value in zip(
            (
                "vocoder_used",
                "neural_codec_used",
                "acoustic_system",
                "vocoder",
                "neural_codec_type",
            ),
            values,
        ):
            assert (
                rows[column].isna().all()
                if value is None
                else rows[column].eq(value).all()
            )
        assert rows.librispeech_segment.eq("librispeech-" + rows.original_segment).all()
        if system == "original":
            assert rows.spoof_det.eq("bonafide").all()
            assert rows.speaker.eq(rows.librispeech_speaker).all()
            assert rows.gender.eq(rows.source_gender).all()
            assert rows.spoof_system.isna().all()
        else:
            assert rows.spoof_det.eq("spoof").all()
            assert rows.spoof_system.eq(f"voiceprivacy2024-{system}").all()
            assert rows.gender.isna().all()
            if system in ("B3", "T8-5"):
                assert rows.speaker.isna().all()
            else:
                assert rows.speaker.eq(rows.librispeech_speaker).all()
    assert segments.loc[segments.condition.eq("T8-5"), "spoof_method"].isna().all()


@pytest.mark.parametrize("kaldi", [False, True])
def test_official_and_spoof_protocols_resolve(
    corpus: Path, tmp_path: Path, kaldi: bool
) -> None:
    dataset = _prepare(corpus, tmp_path / "prepared", subset="all", use_kaldi_ids=kaldi)
    segments = dataset.segments().df
    enrollments = dict(dataset.enrollments())
    trials = dict(dataset.trials())
    for split in ("dev", "eval"):
        spoof = trials[f"trials_spoof_det_{split}"]
        assert spoof.tar.sum() == 4
        assert spoof.non.sum() == 28
        assert segments.loc[spoof.seg_set, "role"].eq("trials").all()
        for system in SYSTEMS:
            emap = enrollments[f"enroll_{split}_{system}"].df
            assert set(emap.segmentid) <= set(segments.index)
            for gender in ("f", "m"):
                key = trials[f"trials_sv_{split}_{system}_{gender}"]
                assert set(key.model_set) <= set(emap.index)
                assert set(key.seg_set) <= set(segments.index)
                assert key.tar.sum() == key.non.sum() == 2
                assert segments.loc[key.seg_set, "source_gender"].eq(gender).all()
                for model, uid in zip(*np.where(key.tar)):
                    assert key.model_set[model].endswith(
                        segments.loc[key.seg_set[uid], "librispeech_speaker"]
                    )
            combined = trials[f"trials_sv_{split}_{system}"]
            assert combined.tar.sum() == combined.non.sum() == 4
            # Female/male cross-products were never listed as trials.
            assert not (combined.tar | combined.non).all()
    assert segments.index.str.startswith("libri-").all() == kaldi


def test_separate_enrollment_and_trial_outputs_share_model_ids(
    corpus: Path, tmp_path: Path
) -> None:
    enrollment = _prepare(
        corpus,
        tmp_path / "enroll",
        subset="eval_enroll",
        systems=["original", "B4", "T25-1"],
    )
    trials = _prepare(
        corpus, tmp_path / "trials", subset="eval", systems=["original", "B4", "T25-1"]
    )
    assert not set(enrollment.segments().df.index) & set(trials.segments().df.index)
    for system in ("original", "B4", "T25-1"):
        emap = dict(enrollment.enrollments())[f"enroll_eval_{system}"]
        key = dict(trials.trials())[f"trials_sv_eval_{system}"]
        assert set(key.model_set) <= set(emap.index)


def test_unlisted_trials_are_not_created(corpus: Path, tmp_path: Path) -> None:
    path = corpus / "B3/data/libri_dev_trials_f_B3/trials"
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[1:]) + "\n")
    dataset = _prepare(corpus, tmp_path / "prepared", subset="dev", systems=["B3"])
    key = dict(dataset.trials())["trials_sv_dev_B3_f"]
    assert (key.tar | key.non).sum() == 3
    assert "trials_spoof_det_dev" not in dict(dataset.trials())


@pytest.mark.parametrize("systems", [[], ["original"], ["bad"], ["B3", "B3"]])
def test_invalid_training_systems(tmp_path: Path, systems) -> None:
    with pytest.raises(ValueError):
        Prep(tmp_path, tmp_path / "out", subset="train", systems=systems)


@pytest.mark.parametrize(
    "damage",
    [
        "missing_b4",
        "extra_b4",
        "missing_audio",
        "corrupt_audio",
        "duplicate_metadata",
        "gender",
        "missing_enrollment",
        "bad_trial",
        "duplicate_trial",
        "target_mismatch",
    ],
)
def test_bad_input_reports_context(corpus: Path, tmp_path: Path, damage: str) -> None:
    system = "B4" if damage.endswith("b4") else "B3"
    directory = _directory(corpus, system, "dev", "trials_f")
    expected = ""
    if damage in ("missing_b4", "extra_b4"):
        path = directory / "wav/1-10-0002.wav"
        if damage == "missing_b4":
            path.unlink()
        else:
            sf.write(directory / "wav/999-9990-0002.wav", np.zeros(160), 16000)
        expected = "B4 audio IDs differ"
    elif damage in ("missing_audio", "corrupt_audio"):
        path = directory / "wav/1-10-0002.wav"
        path.unlink() if damage == "missing_audio" else path.write_text("broken")
        expected = "Cannot inspect VoicePrivacy recording.*1-10-0002"
    elif damage == "duplicate_metadata":
        path = directory / "utt2spk"
        path.write_text(path.read_text() + "1-10-0002 1\n")
        expected = "utt2spk:3"
    elif damage == "gender":
        (directory / "spk2gender").write_text("1 m\n2 f\n")
        expected = "Source gender disagrees"
    elif damage == "missing_enrollment":
        path = _directory(corpus, system, "dev", "enrolls") / "enrolls"
        path.write_text("1-10-0001\n")
        expected = "Enrollment IDs disagree"
    else:
        path = directory / "trials"
        if damage == "duplicate_trial":
            path.write_text(path.read_text() + path.read_text().splitlines()[0] + "\n")
        else:
            path.write_text(
                "99 1-10-0002 target\n"
                if damage == "bad_trial"
                else "1 1-10-0002 nontarget\n"
            )
        expected = "trials:"
    output = tmp_path / "prepared"
    with pytest.raises((ValueError, RuntimeError), match=expected):
        _prepare(corpus, output, subset="dev", systems=[system])
    assert not (output / ".done").exists()
