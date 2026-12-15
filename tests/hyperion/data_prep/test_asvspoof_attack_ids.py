"""Cross-edition ASVspoof attack identifiers and replay metadata."""

from pathlib import Path

import pandas as pd
import pytest

from hyperion.data_prep import (
    ASVSpoof2015DataPrep,
    ASVSpoof2017DataPrep,
    ASVSpoof2019DataPrep,
    ASVSpoof2021DataPrep,
)
from hyperion.data_prep.asvspoof2024 import _ATTACKS
from hyperion.data_prep.asvspoof_acoustic import ACOUSTIC_SYSTEMS
from hyperion.utils import HyperDataset, RecordingSet


@pytest.fixture
def fake_durations(monkeypatch: pytest.MonkeyPatch) -> None:
    """Avoid reading audio while exercising saved metadata and class tables."""

    def get_durations(recordings: RecordingSet, num_threads: int) -> None:
        recordings["duration"] = 0.1
        recordings["sample_freq"] = 16000

    monkeypatch.setattr(RecordingSet, "get_durations", get_durations)


def test_2015_attack_ids_and_class_descriptions(
    tmp_path: Path, fake_durations: None
) -> None:
    root = tmp_path / "corpus"
    protocol = root / "CM_protocol/cm_train.trn"
    protocol.parent.mkdir(parents=True)
    rows = [f"T2 attack_{i} S{i} spoof" for i in range(1, 11)]
    protocol.write_text("\n".join(rows + ["T2 T2_2 human human"]) + "\n")
    audio = root / "wav"
    audio.mkdir()
    for name in [f"attack_{i}" for i in range(1, 11)] + ["T2_2"]:
        (audio / f"{name}.wav").touch()

    output = tmp_path / "output"
    ASVSpoof2015DataPrep(root, "train", output, num_threads=1).prepare()
    dataset = HyperDataset.load(output, lazy=False)
    segments = dataset.segments().df
    assert segments["asvspoof_speaker"].notna().all()
    assert "tts_vc_target_speaker" not in segments
    assert segments.loc["attack_1", "spoof_system"] == "asvspoof2015-S1"
    assert segments.loc["T2_2", "spoof_system"] == "bonafide"
    assert segments.loc["attack_1", "acoustic_system"] == "frame_selection_VC"
    assert pd.isna(segments.loc["T2_2", "acoustic_system"])
    for i in range(1, 11):
        assert segments.loc[f"attack_{i}", "spoof_method"] == (
            "TTS" if i in (3, 4, 10) else "VC"
        )
        assert pd.notna(segments.loc[f"attack_{i}", "acoustic_system"])
    assert pd.isna(segments.loc["T2_2", "spoof_method"])
    assert pd.isna(segments.loc["T2_2", "vocoder"])
    assert pd.isna(segments.loc["attack_10", "vocoder"])
    assert segments.loc["attack_1", "vocoder"] == "STRAIGHT"
    assert set(dict(dataset.classes())["vocoder"].df.index) == {"STRAIGHT", "MLSA"}
    assert set(dict(dataset.classes())["spoof_method"].df.index) == {"TTS", "VC"}
    assert segments.language.eq("eng").all()
    classes = dict(dataset.classes())["spoof_system"].df
    assert "frame-selection" in classes.loc["asvspoof2015-S1", "description"]
    assert classes.loc["bonafide", "description"] == "non spoof"
    acoustic = dict(dataset.classes())["acoustic_system"].df
    assert "frame_selection_VC" in acoustic.index
    assert (output / "acoustic_system.csv").is_file()


@pytest.mark.parametrize(
    "access,attack,expected,method",
    [
        ("LA", "A07", "asvspoof2019-A07", "TTS"),
        ("LA", "A17", "asvspoof2019-A17", "VC"),
        ("PA", "AC", "asvspoof2019-pa-AC", "replay"),
    ],
)
def test_2019_saved_attack_classes_and_language(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_durations: None,
    access: str,
    attack: str,
    expected: str,
    method: str,
) -> None:
    root = tmp_path / "corpus"
    protocol_dir = root / access / f"ASVspoof2019_{access}_cm_protocols"
    protocol_dir.mkdir(parents=True)
    protocol = protocol_dir / f"ASVspoof2019.{access}.cm.train.trn.txt"
    protocol.write_text(
        f"{access}_0001 {access}_T_1 aaa {attack} spoof\n"
        f"{access}_0001 {access}_T_2 aaa - bonafide\n"
    )
    audio = root / access / f"ASVspoof2019_{access}_train"
    audio.mkdir()
    for name in (f"{access}_T_1", f"{access}_T_2"):
        (audio / f"{name}.flac").touch()
    monkeypatch.setattr(
        ASVSpoof2019DataPrep,
        "_get_vctk_metadata",
        lambda self, frame: frame.assign(speaker=frame.asvspoof_speaker),
    )

    output = tmp_path / "output"
    ASVSpoof2019DataPrep(root, f"{access.lower()}_train", output).prepare()
    dataset = HyperDataset.load(output, lazy=False)
    segments = dataset.segments().df
    spoof = segments.loc[f"ASVSpoof2019-{access}_T_1"]
    genuine = segments.loc[f"ASVSpoof2019-{access}_T_2"]
    assert spoof.spoof_system == expected
    assert spoof.spoof_method == method
    assert pd.isna(genuine.spoof_system) and pd.isna(genuine.spoof_method)
    assert segments.language.eq("eng").all()
    assert segments.original_bandwidth.eq(8000).all()
    assert segments.dataset.eq("asvspoof2019").all()
    assert segments.corpusid.eq("asvspoof2019").all()
    assert expected in dict(dataset.classes())["spoof_system"].df.index
    assert method in dict(dataset.classes())["spoof_method"].df.index
    assert genuine.vocoder_used == "N" and genuine.neural_codec_used == "N"
    assert spoof.neural_codec_used == "N"
    if access == "LA":
        if attack == "A07":
            assert spoof.vocoder == "WORLD+GAN"
            assert spoof.vocoder_used == "Y"
        else:
            assert pd.isna(spoof.vocoder)
            assert spoof.vocoder_used == "N"
        assert pd.isna(genuine.vocoder)
        acoustic = "LSTM_TTS" if attack == "A07" else "VAE_VC"
        assert spoof.acoustic_system == acoustic
        assert pd.isna(genuine.acoustic_system)
        assert acoustic in dict(dataset.classes())["acoustic_system"].df.index
    else:
        assert spoof.vocoder_used == "N"
        assert "vocoder" not in dict(dataset.classes())
        assert "acoustic_system" not in segments


def test_2019_la_source_speaker_and_target_metadata(
    tmp_path: Path, fake_durations: None
) -> None:
    root = tmp_path / "corpus"
    protocol_dir = root / "LA/ASVspoof2019_LA_cm_protocols"
    protocol_dir.mkdir(parents=True)
    rows = [
        ("LA_T_1", "A05", "spoof", "-", "p305", "p257_317"),
        ("LA_T_2", "A01", "spoof", "-", "p276", "-"),
        ("LA_T_3", "-", "bonafide", "p229_287", "-", "-"),
        ("LA_T_4", "A06", "spoof", "-", "p305", "-"),
        ("LA_T_5", "A13", "spoof", "-", "p305", "-"),
    ]
    (protocol_dir / "ASVspoof2019.LA.cm.train.trn.txt").write_text(
        "".join(
            f"LA_0001 {file} - {attack} {label}\n" for file, attack, label, *_ in rows
        )
    )
    (root / "ASVspoof2019_LA_VCTK_MetaInfo.tsv").write_text(
        "ASVspoof_ID\tVCTK_ID\tTTS_VC_target_speaker\tTTS_text\tVC_source_VCTK_ID\n"
        + "".join(
            f"{file}\t{original}\t{target}\t-\t{source}\n"
            for file, _, _, original, target, source in rows
        )
    )
    audio = root / "LA/ASVspoof2019_LA_train"
    audio.mkdir()
    for file, *_ in rows:
        (audio / f"{file}.flac").touch()
    output = tmp_path / "prepared"
    ASVSpoof2019DataPrep(root, "la_train", output).prepare()
    dataset = HyperDataset.load(output, lazy=False)
    segments = dataset.segments().df
    assert segments.loc["ASVSpoof2019-LA_T_1", "speaker"] == "vctk-p257"
    assert segments.loc["ASVSpoof2019-LA_T_1", "tts_vc_target_speaker"] == "vctk-p305"
    assert (
        segments.loc["ASVSpoof2019-LA_T_1", "original_tts_vc_target_speaker"] == "p305"
    )
    assert pd.isna(segments.loc["ASVSpoof2019-LA_T_2", "speaker"])
    assert segments.loc["ASVSpoof2019-LA_T_2", "tts_vc_target_speaker"] == "vctk-p276"
    assert segments.loc["ASVSpoof2019-LA_T_3", "speaker"] == "vctk-p229"
    assert (
        segments.loc[["ASVSpoof2019-LA_T_4", "ASVSpoof2019-LA_T_5"], "speaker"]
        .isna()
        .all()
    )
    assert set(dict(dataset.classes())["speaker"].df.index) == {
        "vctk-p229",
        "vctk-p257",
    }


def test_2017_sentence_id_is_not_an_attack_id(
    tmp_path: Path, fake_durations: None
) -> None:
    root = tmp_path / "corpus"
    protocol = root / "protocol_V2/ASVspoof2017_V2_train.trn.txt"
    protocol.parent.mkdir(parents=True)
    protocol.write_text(
        "T_1.wav genuine M0002 S01 - - -\n" "T_2.wav spoof M0002 S01 - - -\n"
    )
    frame = ASVSpoof2017DataPrep(root, "train", tmp_path / "out")._get_metadata()
    assert frame.iloc[0].reddots_sentence == "S01"
    assert frame.iloc[0].language == "eng"
    assert "spoof_system" not in frame
    assert pd.isna(frame.loc["T_1.wav", "spoof_method"])
    assert frame.loc["T_2.wav", "spoof_method"] == "replay"
    audio = root / "ASVspoof2017_V2_train"
    audio.mkdir()
    for name in ("T_1.wav", "T_2.wav"):
        (audio / name).touch()
    output = tmp_path / "saved"
    ASVSpoof2017DataPrep(root, "train", output).prepare()
    dataset = HyperDataset.load(output, lazy=False)
    assert dataset.segments().df.loc["T_2.wav", "spoof_method"] == "replay"
    assert pd.isna(dataset.segments().df.loc["T_1.wav", "spoof_method"])
    assert set(dict(dataset.classes())["spoof_method"].df.index) == {"replay"}


def test_2021_df_vctk_source_and_vcc_speaker_handling(tmp_path: Path) -> None:
    root = tmp_path / "corpus"
    root.mkdir()
    (root / "ASVspoof2021_DF_VCTK_MetaInfo.tsv").write_text(
        "ASVspoof_ID\tVCTK_ID\tTTS_VC_target_speaker\tTTS_text\tVC_source_VCTK_ID\n"
        "DF_E_1\t-\tp305\t-\tp257_317\n"
        "DF_E_2\tp229_287\t-\t-\t-\n"
    )
    (root / "ASVspoof2021_DF_VCC_MetaInfo.tsv").write_text(
        "ASVspoof_ID\tVCC_ID\tTTS_VC_target_speaker\tTTS_text\tVC_source_VCC_ID\n"
        "DF_E_3\t-\tTEF2\t-\tSEF2_E30007\n"
    )
    frame = pd.DataFrame(
        {
            "file": ["DF_E_1", "DF_E_2", "DF_E_3"],
            "spoof_det": ["spoof", "bonafide", "spoof"],
            "spoof_method": ["VC", None, "VC"],
            "asvspoof_speaker": ["target1", "target2", "target3"],
        }
    ).set_index("file", drop=False)
    prep = ASVSpoof2021DataPrep(root, "df_eval", tmp_path / "out")
    mapped = prep._get_vctk_vcc_metadata(frame)
    assert mapped.loc["DF_E_1", "speaker"] == "vctk-p257"
    assert mapped.loc["DF_E_1", "tts_vc_target_speaker"] == "vctk-p305"
    assert mapped.loc["DF_E_1", "original_tts_vc_target_speaker"] == "p305"
    assert mapped.loc["DF_E_2", "speaker"] == "vctk-p229"
    assert pd.isna(mapped.loc["DF_E_3", "speaker"])
    assert mapped.loc["DF_E_3", "tts_vc_target_speaker"] == "TEF2"
    assert mapped.loc["DF_E_3", "vc_source_vcc_id"] == "SEF2_E30007"


@pytest.mark.parametrize(
    "access,rows,expected",
    [
        (
            "LA",
            "LA_1 LA_E_1 alaw ita_tx A07 spoof notrim eval\n"
            "LA_1 LA_E_2 alaw ita_tx - bonafide notrim eval\n",
            {"LA_E_1": "asvspoof2019-A07"},
        ),
        (
            "DF",
            "LA_1 DF_E_1 nocodec asvspoof A07 spoof notrim eval neural - - - -\n"
            "V1 DF_E_2 nocodec vcc2018 HUB-N03 spoof notrim eval neural - - - -\n"
            "V2 DF_E_3 nocodec vcc2020 Task1-team01 spoof notrim eval neural - - - -\n"
            "LA_1 DF_E_4 nocodec asvspoof - bonafide notrim eval - - - - -\n",
            {
                "DF_E_1": "asvspoof2019-A07",
                "DF_E_2": "vcc2018-HUB-N03",
                "DF_E_3": "vcc2020-Task1-team01",
            },
        ),
    ],
)
def test_2021_attack_origin_namespaces(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    access: str,
    rows: str,
    expected: dict,
) -> None:
    root = tmp_path / "corpus"
    protocol = root / f"keys/{access}/CM/trial_metadata.txt"
    protocol.parent.mkdir(parents=True)
    protocol.write_text(rows)
    monkeypatch.setattr(
        ASVSpoof2021DataPrep, "_get_vctk_vcc_metadata", lambda self, frame: frame
    )
    frame = ASVSpoof2021DataPrep(
        root, f"{access.lower()}_eval", tmp_path / "out"
    )._get_metadata()
    for segment_id, system in expected.items():
        assert frame.loc[segment_id, "spoof_system"] == system
    assert frame.language.eq("eng").all()
    assert frame.loc[frame.spoof_det.eq("bonafide"), "spoof_system"].isna().all()
    assert frame.loc[next(iter(expected)), "spoof_method"] == "TTS"


def test_compatible_acoustic_system_names_across_editions() -> None:
    assert ACOUSTIC_SYSTEMS["asvspoof2015-S10"] == "MaryTTS"
    assert ACOUSTIC_SYSTEMS["asvspoof2019-A04"] == "MaryTTS"
    assert ACOUSTIC_SYSTEMS["asvspoof2019-A16"] == _ATTACKS["A19"][3]
    assert ACOUSTIC_SYSTEMS["asvspoof2019-A10"] == _ATTACKS["A11"][3]
    assert ACOUSTIC_SYSTEMS["asvspoof2019-A11"] == _ATTACKS["A11"][3]
    assert _ATTACKS["A14"][3] == _ATTACKS["A28"][3] == "YourTTS"
    assert (
        ACOUSTIC_SYSTEMS["asvspoof2019-A14"]
        == ACOUSTIC_SYSTEMS["vcc2018-HUB-N10"]
        == ACOUSTIC_SYSTEMS["vcc2020-Task1-team11"]
    )
    assert ACOUSTIC_SYSTEMS["vcc2018-HUB-N08"] == ACOUSTIC_SYSTEMS["vcc2018-HUB-B01"]
    assert len([k for k in ACOUSTIC_SYSTEMS if k.startswith("asvspoof2015-")]) == 10
    assert len([k for k in ACOUSTIC_SYSTEMS if k.startswith("asvspoof2019-")]) == 19


@pytest.mark.parametrize("access", ["LA", "PA"])
def test_2019_enrollment_component_usage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_durations: None, access: str
) -> None:
    root = tmp_path / "corpus"
    audio = root / access / f"ASVspoof2019_{access}_dev"
    audio.mkdir(parents=True)
    (audio / "sample.flac").touch()
    metadata = pd.DataFrame(
        {
            "id": ["ASVSpoof2019-sample"],
            "file": ["sample"],
            "asvspoof_speaker": ["ASVSpoof2019-speaker"],
            "spoof_det": ["bonafide"],
        }
    )
    monkeypatch.setattr(
        ASVSpoof2019DataPrep, "make_enrollments", lambda self: (metadata.copy(), {})
    )
    output = tmp_path / "out"
    ASVSpoof2019DataPrep(root, f"{access.lower()}_dev_enroll", output).prepare()
    segments = HyperDataset.load(output, lazy=False).segments().df
    assert segments.vocoder_used.eq("N").all()
    assert segments.neural_codec_used.eq("N").all()


@pytest.mark.parametrize("access", ["LA", "DF"])
def test_2021_saved_acoustic_systems(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_durations: None,
    access: str,
) -> None:
    root = tmp_path / "corpus"
    protocol = root / f"keys/{access}/CM/trial_metadata.txt"
    protocol.parent.mkdir(parents=True)
    if access == "LA":
        rows = (
            "LA_1 LA_E_1 alaw ita_tx A10 spoof notrim eval\n"
            "LA_1 LA_E_2 alaw ita_tx - bonafide notrim eval\n"
        )
        expected = {"LA_E_1": "Tacotron2"}
        empty = ["LA_E_2"]
    else:
        rows = (
            "LA_1 DF_E_1 nocodec asvspoof A10 spoof notrim eval neural - - - -\n"
            "V1 DF_E_2 nocodec vcc2018 HUB-N10 spoof notrim eval neural - - - -\n"
            "V2 DF_E_3 nocodec vcc2020 Task1-team23 spoof notrim eval neural - - - -\n"
            "V2 DF_E_4 nocodec vcc2020 Task2-team23 spoof notrim eval neural - - - -\n"
            "V2 DF_E_5 nocodec vcc2020 Task1-team18 spoof notrim eval neural - - - -\n"
            "V1 DF_E_6 nocodec vcc2018 HUB-N03 spoof notrim eval neural - - - -\n"
            "LA_1 DF_E_7 nocodec asvspoof - bonafide notrim eval - - - - -\n"
            "V1 DF_E_8 nocodec vcc2018 - bonafide notrim eval - - - - -\n"
            "LA_1 DF_E_9 nocodec asvspoof A14 spoof notrim eval neural - - - -\n"
            "V1 DF_E_10 nocodec vcc2018 HUB-B01 spoof notrim eval traditional_vocoder - - - -\n"
        )
        expected = {
            "DF_E_1": "Tacotron2",
            "DF_E_2": "ASR_feature_LSTM_VC",
            "DF_E_3": "Transformer_VC",
            "DF_E_4": "CycleVAE",
            "DF_E_9": "ASR_feature_LSTM_VC",
            "DF_E_10": "sprocket",
        }
        empty = ["DF_E_5", "DF_E_6", "DF_E_7", "DF_E_8"]
    protocol.write_text(rows)
    audio = root / f"ASVspoof2021_{access}_eval"
    audio.mkdir()
    for row in rows.splitlines():
        (audio / f"{row.split()[1]}.flac").touch()
    monkeypatch.setattr(
        ASVSpoof2021DataPrep,
        "_get_vctk_vcc_metadata",
        lambda self, frame: frame.assign(speaker=frame.asvspoof_speaker),
    )
    monkeypatch.setattr(ASVSpoof2021DataPrep, "make_trials", lambda self: {})
    output = tmp_path / "out"
    ASVSpoof2021DataPrep(root, f"{access.lower()}_eval", output).prepare()
    dataset = HyperDataset.load(output, lazy=False)
    segments = dataset.segments().df
    for segment_id, label in expected.items():
        assert segments.loc[segment_id, "acoustic_system"] == label
    assert segments.loc[empty, "acoustic_system"].isna().all()
    if access == "DF":
        assert segments.loc["DF_E_10", "vocoder_used"] == "N"
        assert (
            segments.loc[[f"DF_E_{i}" for i in range(2, 7)], "spoof_method"]
            .eq("VC")
            .all()
        )
        assert segments.loc["DF_E_1", "spoof_method"] == "TTS"
        assert segments.loc["DF_E_9", "spoof_method"] == "TTS_VC"
        assert segments.loc[["DF_E_7", "DF_E_8"], "spoof_method"].isna().all()
        assert set(dict(dataset.classes())["spoof_method"].df.index) == {
            "TTS",
            "TTS_VC",
            "VC",
        }
    acoustic = dict(dataset.classes())["acoustic_system"].df
    assert set(acoustic.index) == set(expected.values())
    assert (output / "acoustic_system.csv").is_file()


def test_2021_unknown_only_saves_empty_acoustic_class(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_durations: None
) -> None:
    root = tmp_path / "corpus"
    protocol = root / "keys/DF/CM/trial_metadata.txt"
    protocol.parent.mkdir(parents=True)
    protocol.write_text(
        "V1 DF_E_1 nocodec vcc2018 HUB-N03 spoof notrim eval neural - - - -\n"
    )
    audio = root / "ASVspoof2021_DF_eval"
    audio.mkdir()
    (audio / "DF_E_1.flac").touch()
    monkeypatch.setattr(
        ASVSpoof2021DataPrep,
        "_get_vctk_vcc_metadata",
        lambda self, frame: frame.assign(speaker=frame.asvspoof_speaker),
    )
    output = tmp_path / "out"
    ASVSpoof2021DataPrep(root, "df_eval", output).prepare()
    dataset = HyperDataset.load(output, lazy=False)
    assert dataset.segments().df.acoustic_system.isna().all()
    assert dict(dataset.classes())["acoustic_system"].df.empty
    assert (output / "acoustic_system.csv").is_file()


@pytest.mark.parametrize(
    "access,conditions",
    [
        ("LA", ["none", "alaw", "pstn", "g722", "ulaw", "gsm", "opus"]),
        (
            "DF",
            [
                "nocodec",
                "low_mp3",
                "high_mp3",
                "low_m4a",
                "high_m4a",
                "low_ogg",
                "high_ogg",
                "mp3m4a",
                "oggm4a",
            ],
        ),
    ],
)
def test_2021_codec_metadata_round_trip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_durations: None,
    access: str,
    conditions: list[str],
) -> None:
    root = tmp_path / "corpus"
    protocol = root / f"keys/{access}/CM/trial_metadata.txt"
    protocol.parent.mkdir(parents=True)
    audio = root / f"ASVspoof2021_{access}_eval"
    audio.mkdir()
    rows = []
    for index, condition in enumerate(conditions, 1):
        segment = f"{access}_E_{index}"
        if access == "LA":
            rows.append(f"LA_1 {segment} {condition} ita_tx A10 spoof notrim eval")
        else:
            rows.append(
                f"LA_1 {segment} {condition} asvspoof A10 spoof notrim eval neural - - - -"
            )
        (audio / f"{segment}.flac").touch()
    protocol.write_text("\n".join(rows) + "\n")
    monkeypatch.setattr(
        ASVSpoof2021DataPrep,
        "_get_vctk_vcc_metadata",
        lambda self, frame: frame.assign(speaker=frame.asvspoof_speaker),
    )
    monkeypatch.setattr(ASVSpoof2021DataPrep, "make_trials", lambda self: {})
    output = tmp_path / "prepared"
    ASVSpoof2021DataPrep(root, f"{access.lower()}_eval", output).prepare()
    dataset = HyperDataset.load(output, lazy=False)
    segments = dataset.segments().df.set_index("codec_raw")
    codecs = dict(dataset.classes())["codec"].df
    assert pd.isna(segments.loc[conditions[0], "codec"])
    assert len(codecs) == len(conditions) - 1
    for index, condition in enumerate(conditions[1:], 2):
        codec_id = f"asvspoof2021-{access.lower()}-C{index:02d}"
        assert segments.loc[condition, "codec"] == codec_id
        assert codec_id in codecs.index
        assert (
            codecs.loc[codec_id, "codec_name"] == segments.loc[condition, "codec_name"]
        )
    if access == "LA":
        for condition in ("alaw", "pstn", "ulaw", "gsm"):
            assert segments.loc[condition, "original_bandwidth"] == 4000
        for condition in ("none", "g722", "opus"):
            assert segments.loc[condition, "original_bandwidth"] == 8000
        assert pd.isna(segments.loc["pstn", "codec_bitrate_min_kbps"])
        assert "unknown" in segments.loc["pstn", "codec_bitrate_description"]
    else:
        assert segments.original_bandwidth.eq(8000).all()
        assert segments.loc["low_mp3", "codec_bitrate_min_kbps"] == 80
        assert segments.loc["low_mp3", "codec_bitrate_max_kbps"] == 120
        for condition in ("mp3m4a", "oggm4a"):
            assert pd.isna(segments.loc[condition, "codec_bitrate_min_kbps"])
            assert pd.isna(segments.loc[condition, "codec_bitrate_max_kbps"])
            assert ";" in segments.loc[condition, "codec_bitrate_description"]
    assert dataset.recordings().df.sample_freq.eq(16000).all()


def test_2021_unknown_codec_condition_rejected(tmp_path: Path) -> None:
    prep = ASVSpoof2021DataPrep(tmp_path, "la_eval", tmp_path / "out")
    with pytest.raises(ValueError, match="Unknown ASVspoof2021 LA codec"):
        prep._add_codec_metadata(pd.DataFrame({"codec": ["unsupported"]}))


def test_2021_vocoder_source_and_task_qualification(tmp_path, monkeypatch):
    root = tmp_path / "corpus"
    protocol = root / "keys/DF/CM/trial_metadata.txt"
    protocol.parent.mkdir(parents=True)
    protocol.write_text(
        "S X1 nocodec asvspoof A07 spoof notrim eval neural - - - -\n"
        "S X2 nocodec vcc2018 HUB-N10 spoof notrim eval neural - - - -\n"
        "S X3 nocodec vcc2018 SPO-N10 spoof notrim eval neural - - - -\n"
        "S X4 nocodec vcc2020 Task1-team23 spoof notrim eval neural - - - -\n"
        "S X5 nocodec vcc2020 Task2-team23 spoof notrim eval neural - - - -\n"
        "S X6 nocodec vcc2020 Task1-team18 spoof notrim eval unknown - - - -\n"
        "S X7 nocodec asvspoof - bonafide notrim eval bonafide - - - -\n"
    )
    monkeypatch.setattr(
        ASVSpoof2021DataPrep, "_get_vctk_vcc_metadata", lambda self, frame: frame
    )
    frame = ASVSpoof2021DataPrep(root, "df_eval", tmp_path / "out")._get_metadata()
    assert frame.loc["X1", "vocoder"] == "WORLD+GAN"
    assert frame.loc["X2", "vocoder"] == "WaveNet"
    assert pd.isna(frame.loc["X3", "vocoder"])
    assert frame.loc["X4", "vocoder"] == "ParallelWaveGAN"
    assert frame.loc["X5", "vocoder"] == "WaveNet"
    assert pd.isna(frame.loc["X6", "vocoder"])
    assert pd.isna(frame.loc["X7", "vocoder"])
    assert frame.loc["X6", "original_vocoder_type"] == "unknown"
    assert frame.loc["X7", "original_vocoder_type"] == "bonafide"
