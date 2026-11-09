import csv
from pathlib import Path

import pandas as pd

from hyperion.data_prep.vctk import VCTKDataPrep


def test_vctk_metadata_uses_common_voice_english_dialect_codes(tmp_path: Path) -> None:
    speaker_info = tmp_path / "speaker-info.txt"
    speaker_info.write_text(
        "ID AGE GENDER ACCENTS REGION\n"
        "225 23 F English Surrey\n"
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
    assert metadata.loc["vctk-225", "dialect"] == "eng-gbr"
    assert metadata.loc["vctk-225", "dialect_detail"] == "eng-gbr-surrey"
    assert metadata.loc["vctk-238", "dialect"] == "eng-gbr"
    assert metadata.loc["vctk-238", "dialect_detail"] == "eng-gbr-belfast"
    assert metadata.loc["vctk-245", "dialect"] == "eng-gbr"
    assert metadata.loc["vctk-245", "dialect_detail"] == "eng-gbr-northern-ireland"
    assert metadata.loc["vctk-246", "dialect_detail"] == "eng-gbr-scotland"
    assert metadata.loc["vctk-247", "dialect_detail"] == "eng-usa-new-england"
    assert metadata.loc["vctk-248", "dialect_detail"] == "eng-can-ontario"
    assert metadata.loc["vctk-249", "dialect"] == "eng-zaf"
    assert pd.isna(metadata.loc["vctk-249", "dialect_detail"])
    assert metadata.loc["vctk-250", "dialect"] == "eng-aus"
    assert pd.isna(metadata.loc["vctk-250", "dialect_detail"])
    assert metadata.loc["vctk-251", "dialect"] == "eng-irl"
    assert metadata.loc["vctk-252", "dialect"] == "eng-nzl"
    assert metadata.loc["vctk-253", "dialect"] == "eng-ind"
    assert metadata.loc["vctk-254", "dialect_detail"] == "eng-gbr-north-england"
    assert metadata.loc["vctk-255", "dialect_detail"] == "eng-gbr-west-country"
    assert metadata.loc["vctk-256", "dialect_detail"] == "eng-gbr-south-england"
    assert metadata.loc["vctk-257", "dialect_detail"] == "eng-gbr-southeast-england"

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
