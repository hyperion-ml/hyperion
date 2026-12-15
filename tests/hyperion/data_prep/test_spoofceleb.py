import subprocess
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from hyperion.data_prep import DataPrep, SpoofCelebDataPrep
from hyperion.data_prep.spoofceleb import (
    spoofceleb_acoustic_system_dict,
    spoofceleb_vocoder_dict,
)
from hyperion.utils import HyperDataset
from hyperion.utils.sparse_trial_key import SparseTrialKey


def _make_corpus(root: Path) -> None:
    video = "abc-def_123"
    layouts = {
        "train": [
            ("a00", "id12345", f"{video}-00001-001.flac"),
            ("a00", "id12345", f"{video}-00002-001.flac"),
            ("a01", "id12345", f"{video}-00001-001.flac"),
            ("a00", "id54321", f"{video}-00001-001.flac"),
        ],
        "development": [
            ("a00", "id12345", f"{video}-00001-001.flac"),
            ("a01", "id12345", f"{video}-00001-001.flac"),
        ],
        "evaluation": [
            ("a00", "id12345", f"{video}-00001-001.flac"),
            ("a01", "id12345", f"{video}-00001-001.flac"),
        ],
    }
    metadata = root / "metadata"
    protocols = root / "protocol"
    metadata.mkdir(parents=True)
    protocols.mkdir()
    for subset, rows in layouts.items():
        records = []
        for attack, speaker, filename in rows:
            relative = f"{attack}/{speaker}/{filename}"
            audio = root / "flac" / subset / relative
            audio.parent.mkdir(parents=True, exist_ok=True)
            samples = np.linspace(-0.1, 0.1, 1600, dtype=np.float32)
            sf.write(audio, samples, 16000)
            records.append({"file": relative, "speaker": speaker, "attack": attack})
        pd.DataFrame(records).to_csv(metadata / f"{subset}.csv", index=False)

    for subset in ("development", "evaluation"):
        records = pd.read_csv(metadata / f"{subset}.csv")
        sdd = pd.DataFrame(
            {
                "file": records.file,
                "spoof": records.attack.map({"a00": "bonafide", "a01": "spoof"}),
            }
        )
        sdd.to_csv(protocols / f"sdd_{subset}_evaluation_protocol.csv", index=False)
        a00 = records.loc[records.attack == "a00", "file"].iloc[0]
        spoof = records.loc[records.attack == "a01", "file"].iloc[0]
        pd.DataFrame([[a00, a00, "target"], [a00, spoof, "spoof"]]).to_csv(
            protocols / f"sasv_{subset}_evaluation_protocol.csv",
            index=False,
            header=False,
        )


@pytest.fixture
def spoofceleb_corpus(tmp_path: Path) -> Path:
    root = tmp_path / "spoofceleb"
    _make_corpus(root)
    return root


def test_spoofceleb_is_registered_and_rejects_eval_concatenation(
    spoofceleb_corpus: Path, tmp_path: Path
) -> None:
    assert DataPrep.registry["spoofceleb"] is SpoofCelebDataPrep
    with pytest.raises(ValueError, match="only supported for subset=train"):
        SpoofCelebDataPrep(spoofceleb_corpus, "dev", tmp_path / "bad", cat_videos=True)


@pytest.mark.parametrize("subset", ["train", "dev", "eval"])
def test_spoofceleb_standard_outputs_round_trip(
    spoofceleb_corpus: Path, tmp_path: Path, subset: str
) -> None:
    output = tmp_path / subset
    prep = SpoofCelebDataPrep(
        spoofceleb_corpus, subset, output, target_sample_freq=8000, num_threads=1
    )
    prep.prepare()
    assert (output / ".done").is_file()

    segments = pd.read_csv(
        output / "segments.csv", keep_default_na=False, na_values=[""]
    ).set_index("id")
    assert segments.index.is_unique
    assert segments.index.str.startswith("spoofceleb-").all()
    assert segments.iloc[0].speaker == "id12345"
    assert segments.iloc[0].video_id == "abc-def_123"
    assert segments.iloc[0].voxceleb_segment_id == "id12345-abc-def_123-00001"
    assert "source_file" not in segments.columns
    assert set(segments.spoof_det) == {"bonafide", "spoof"}
    assert set(segments.original_bandwidth) == {8000}
    assert segments.loc[segments.spoof_det == "bonafide", "vocoder"].isna().all()
    assert (
        segments.loc[segments.spoof_det == "bonafide", "acoustic_system"].isna().all()
    )
    assert segments.loc[segments.spoof_det == "bonafide", "spoof_method"].isna().all()
    assert segments.loc[segments.spoof_det == "spoof", "spoof_method"].eq("TTS").all()
    assert (
        segments.loc[segments.spoof_system == "spoofceleb-a01", "acoustic_system"]
        .eq("VITS")
        .all()
    )
    assert (
        segments.loc[segments.spoof_system == "spoofceleb-a01", "vocoder"].isna().all()
    )

    dataset = HyperDataset.load(output, lazy=False, sparse_trials=True)
    assert len(dataset.segments()) == len(segments)
    recordings = pd.read_csv(output / "recordings.csv")
    assert set(recordings.target_sample_freq) == {8000}
    assert set(recordings.sample_freq) == {16000}
    assert (segments.duration > 0).all()
    assert set(segments.spoof_system) == {"spoofceleb-a00", "spoofceleb-a01"}
    assert set(pd.read_csv(output / "spoof_method.csv").id) == {"TTS"}
    assert set(pd.read_csv(output / "acoustic_system.csv").id) == {"VITS"}
    assert "vocoder" not in dict(dataset.classes())
    expected_speakers = {"id12345", "id54321"} if subset == "train" else {"id12345"}
    assert set(pd.read_csv(output / "speaker.csv").id) == expected_speakers
    if subset != "train":
        sdd = pd.read_csv(output / "trials_sdd.csv")
        sasv = pd.read_csv(output / "trials_sasv.csv")
        assert set(sdd.targettype) == {"target", "nontarget"}
        assert set(sasv.targettype) == {"target", "spoof"}
        sparse_key = SparseTrialKey.load_table(output / "trials_sasv.csv")
        assert sparse_key.spoof.nnz == 1
        assert (output / "enrollment_sasv.csv").is_file()
        loaded_trials = dict(dataset.trials())
        loaded_enrollments = dict(dataset.enrollments())
        assert isinstance(loaded_trials["trials_sasv"], SparseTrialKey)
        assert len(loaded_enrollments["enrollment_sasv"]) == 1
        assert "trials_sdd" in loaded_trials
        assert "trials_sasv" in loaded_trials


def test_spoofceleb_cat_videos_preserves_attack_and_membership(
    spoofceleb_corpus: Path, tmp_path: Path
) -> None:
    output = tmp_path / "train_cat"
    SpoofCelebDataPrep(
        spoofceleb_corpus, "train", output, cat_videos=True, num_threads=1
    ).prepare()
    segments = pd.read_csv(
        output / "segments.csv", keep_default_na=False, na_values=[""]
    )
    assert len(segments) == 3
    assert set(
        zip(
            segments.speaker.fillna(segments.tts_vc_target_speaker),
            segments.video_id,
            segments.spoof_system,
        )
    ) == {
        ("id12345", "abc-def_123", "spoofceleb-a00"),
        ("id12345", "abc-def_123", "spoofceleb-a01"),
        ("id54321", "abc-def_123", "spoofceleb-a00"),
    }
    spoof = segments.spoof_det.eq("spoof")
    assert segments.loc[spoof, "speaker"].isna().all()
    assert segments.loc[spoof, "tts_vc_target_speaker"].eq("id12345").all()
    membership = pd.read_csv(output / "segment_membership.csv")
    bona_fide = segments.loc[segments.spoof_system == "spoofceleb-a00", "id"].iloc[0]
    rows = membership.loc[membership.id == bona_fide]
    assert rows.position.tolist() == [1, 2]
    assert rows.voxceleb_segment_id.tolist() == [
        "id12345-abc-def_123-00001",
        "id12345-abc-def_123-00002",
    ]
    recording = pd.read_csv(output / "recordings.csv").set_index("id").loc[bona_fide]
    result = subprocess.run(
        recording.storage_path.removesuffix("| ").rstrip().removesuffix("|"),
        shell=True,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    audio, sample_rate = sf.read(BytesIO(result.stdout))
    assert sample_rate == 16000
    assert len(audio) == 3200


def test_spoofceleb_failure_removes_stale_done_marker(
    spoofceleb_corpus: Path, tmp_path: Path
) -> None:
    metadata = pd.read_csv(spoofceleb_corpus / "metadata" / "train.csv")
    metadata.loc[0, "file"] = "a00/id12345/abc-def_123-99999-001.flac"
    metadata.to_csv(spoofceleb_corpus / "metadata" / "train.csv", index=False)
    output = tmp_path / "failed"
    output.mkdir()
    (output / ".done").touch()
    prep = SpoofCelebDataPrep(spoofceleb_corpus, "train", output)
    with pytest.raises(FileNotFoundError, match="Missing 1 audio files"):
        prep.prepare()
    assert not (output / ".done").exists()


def test_spoofceleb_kaldi_id_order(spoofceleb_corpus: Path, tmp_path: Path) -> None:
    metadata = SpoofCelebDataPrep(
        spoofceleb_corpus, "train", tmp_path / "standard"
    )._read_metadata()
    ids = SpoofCelebDataPrep(
        spoofceleb_corpus, "train", tmp_path / "kaldi", use_kaldi_ids=True
    )._make_ids(metadata)
    assert ids.iloc[0] == "spoofceleb-id12345-a00-abc-def_123-00001-001"


@pytest.mark.parametrize("cat_videos", [False, True])
def test_spoofceleb_valle_codec(
    spoofceleb_corpus: Path, tmp_path: Path, cat_videos: bool
) -> None:
    metadata_path = spoofceleb_corpus / "metadata/train.csv"
    metadata = pd.read_csv(metadata_path)
    for attack in ("a03", "a16"):
        relative = f"{attack}/id12345/abc-def_123-00001-001.flac"
        path = spoofceleb_corpus / "flac/train" / relative
        path.parent.mkdir(parents=True)
        sf.write(path, np.zeros(1600, dtype=np.float32), 16000)
        metadata.loc[len(metadata)] = [relative, "id12345", attack]
    metadata.to_csv(metadata_path, index=False)
    output = tmp_path / "out"
    SpoofCelebDataPrep(
        spoofceleb_corpus, "train", output, cat_videos=cat_videos, num_threads=1
    ).prepare()
    dataset = HyperDataset.load(output, lazy=False)
    segments = dataset.segments().df
    valle = segments.acoustic_system.eq("VALL-E")
    assert valle.sum() == 2
    assert segments.loc[valle, "neural_codec_type"].eq("EnCodec").all()
    assert segments.loc[valle, "vocoder_used"].eq("N").all()
    assert segments.loc[valle, "neural_codec_used"].eq("Y").all()
    bona = segments.spoof_det.eq("bonafide")
    assert segments.loc[bona, ["vocoder_used", "neural_codec_used"]].eq("N").all().all()
    assert segments.loc[~valle, "neural_codec_type"].isna().all()
    assert segments.neural_codec_resynth.eq("N").all()
    assert set(dict(dataset.classes())["neural_codec_type"].df.index) == {"EnCodec"}


def test_spoofceleb_vocoder_labels_match_attack_table() -> None:
    assert spoofceleb_vocoder_dict == {
        "a00": None,
        "a01": None,
        "a02": None,
        "a03": None,
        "a04": None,
        "a05": "DiffWave",
        "a06": "BigVGAN",
        "a07": "WaveGlow",
        "a08": "DiffWave",
        "a09": "BigVGAN",
        "a10": "WaveGlow",
        "a11": None,
        "a12": None,
        "a13": "NSF-HiFiGAN",
        "a14": "HiFi-GAN",
        "a15": None,
        "a16": None,
        "a17": "HiFi-GAN",
        "a18": "NSF-HiFiGAN",
        "a19": None,
        "a20": None,
        "a21": "ParallelWaveGAN",
        "a22": "HiFi-GAN",
        "a23": "NSF-HiFiGAN",
    }


def test_spoofceleb_acoustic_system_labels_match_attack_table() -> None:
    assert spoofceleb_acoustic_system_dict == {
        "a00": None,
        "a01": "VITS",
        "a02": "MQTTS",
        "a03": "VALL-E",
        "a04": "Delay",
        "a05": "Grad-TTS",
        "a06": "Grad-TTS",
        "a07": "Grad-TTS",
        "a08": "MatchaTTS",
        "a09": "MatchaTTS",
        "a10": "MatchaTTS",
        "a11": "MQTTS",
        "a12": "Delay",
        "a13": "Grad-TTS",
        "a14": "MatchaTTS",
        "a15": "MQTTS",
        "a16": "VALL-E",
        "a17": "Grad-TTS",
        "a18": "MatchaTTS",
        "a19": "Multi-scale Transformer",
        "a20": "Multi-scale Transformer",
        "a21": "TransformerTTS",
        "a22": "BVAE-TTS",
        "a23": "BVAE-TTS",
    }
