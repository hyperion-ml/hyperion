import csv
from pathlib import Path

import pandas as pd
import pytest

from hyperion.data_prep.vctk import VCTKDataPrep
from hyperion.utils import HyperDataset, RecordingSet


def test_vctk_metadata_uses_common_voice_english_dialect_codes(tmp_path: Path) -> None:
    speaker_info = tmp_path / "speaker-info.txt"
    speaker_info.write_text(
        "ID AGE GENDER ACCENTS REGION\n"
        "p225 23 F English Surrey\n"
        "238 22 F NorthernIrish Belfast\n"
        "245 25 M Irish CountyDown\n"
        "246 24 F Scottish Aberdeen\n"
        "247 24 F American NewEngland\n"
        "248 22 M Canadian Hamilton\n"
        "249 23 F SouthAfrican Johannesburg\n"
        "250 24 M Australian English\n"
        "251 25 F Irish Dublin\n"
        "252 24 M NewZealand English\n"
        "253 23 F Indian\n"
        "254 23 M English NEEngland\n"
        "255 24 F English SWEngland\n"
        "256 24 M English SouthernEngland\n"
        "257 25 F EnglishSE England\n",
        encoding="utf-8",
    )
    prep = VCTKDataPrep(tmp_path, tmp_path / "out")

    metadata = prep._get_spks_metadata().set_index("id")

    assert metadata["language"].eq("eng").all()
    assert metadata.loc["vctk-p225", "dialect"] == "eng-gbr"
    assert metadata.loc["vctk-p225", "dialect_detail"] == "eng-gbr-surrey"
    assert metadata.loc["vctk-p238", "dialect"] == "eng-gbr"
    assert metadata.loc["vctk-p238", "dialect_detail"] == "eng-gbr-belfast"
    assert metadata.loc["vctk-p245", "dialect"] == "eng-gbr"
    assert metadata.loc["vctk-p245", "dialect_detail"] == "eng-gbr-northern-ireland"
    assert metadata.loc["vctk-p246", "dialect_detail"] == "eng-gbr-scotland"
    assert metadata.loc["vctk-p247", "dialect_detail"] == "eng-usa-new-england"
    assert metadata.loc["vctk-p248", "dialect_detail"] == "eng-can-ontario"
    assert metadata.loc["vctk-p249", "dialect"] == "eng-zaf"
    assert pd.isna(metadata.loc["vctk-p249", "dialect_detail"])
    assert metadata.loc["vctk-p250", "dialect"] == "eng-aus"
    assert pd.isna(metadata.loc["vctk-p250", "dialect_detail"])
    assert metadata.loc["vctk-p251", "dialect"] == "eng-irl"
    assert metadata.loc["vctk-p252", "dialect"] == "eng-nzl"
    assert metadata.loc["vctk-p253", "dialect"] == "eng-ind"
    assert metadata.loc["vctk-p254", "dialect_detail"] == "eng-gbr-north-england"
    assert metadata.loc["vctk-p255", "dialect_detail"] == "eng-gbr-west-country"
    assert metadata.loc["vctk-p256", "dialect_detail"] == "eng-gbr-south-england"
    assert metadata.loc["vctk-p257", "dialect_detail"] == "eng-gbr-southeast-england"

    mapping_path = (
        Path(__file__).resolve().parents[3]
        / "hyperion/data_prep/mozilla_common_voice/dialect_map_en.csv"
    )
    with mapping_path.open(encoding="utf-8", newline="") as stream:
        common_voice_mappings = list(csv.DictReader(stream))
    common_voice_dialects = {
        row["dialect"] for row in common_voice_mappings if row["dialect"]
    }
    common_voice_details = {
        row["dialect_detail"] for row in common_voice_mappings if row["dialect_detail"]
    }
    assert set(metadata["dialect"].dropna()) <= common_voice_dialects
    assert set(metadata["dialect_detail"].dropna()) <= common_voice_details


def test_vctk_speaker_info_and_recordings_share_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "speaker-info.txt").write_text(
        "ID AGE GENDER ACCENTS REGION\np225 23 F English Surrey\n"
    )
    audio = tmp_path / "wav48/p225/p225_001.wav"
    audio.parent.mkdir(parents=True)
    audio.touch()
    monkeypatch.setattr(
        VCTKDataPrep,
        "_get_transcripts",
        lambda self: pd.DataFrame({"id": ["vctk-p225_001"], "text": ["hello"]}),
    )

    def get_durations(recordings: RecordingSet, num_threads: int) -> None:
        recordings["duration"] = 1.0
        recordings["sample_freq"] = 48000

    monkeypatch.setattr(RecordingSet, "get_durations", get_durations)
    output = tmp_path / "out"
    VCTKDataPrep(tmp_path, output).prepare()
    dataset = HyperDataset.load(output, lazy=False)
    segments = dataset.segments().df
    assert segments.loc["vctk-p225_001", "speaker"] == "vctk-p225"
    assert segments.loc["vctk-p225_001", "language"] == "eng"
    assert "vctk-p225" in dict(dataset.classes())["speaker"].df.index
