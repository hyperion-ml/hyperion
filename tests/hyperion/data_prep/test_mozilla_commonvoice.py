"""Accent mapping support for Common Voice preparation."""

from pathlib import Path

import pandas as pd
import pytest

from hyperion.data_prep.mozilla_commonvoice import CommonVoiceDataPrep


def test_load_dialect_map_normalizes_labels_and_keeps_explicit_empty_rows(
    tmp_path: Path,
) -> None:
    """Case and spacing variants resolve while empty mappings remain explicit."""
    mapping_path = tmp_path / "dialect_map.csv"
    mapping_path.write_text(
        "accents,dialect,dialect_detail,status,notes\n"
        '"Standard American English",eng-usa,eng-usa-rus,proposed,\n'
        '" standard   american english ",eng-usa,eng-usa-rus,proposed,\n'
        '"No reliable dialect",,,review,\n',
        encoding="utf-8",
    )

    mapping = CommonVoiceDataPrep._load_dialect_map(mapping_path)

    assert mapping["standard american english"] == ("eng-usa", "eng-usa-rus")
    assert mapping["no reliable dialect"] == (None, None)


def test_load_dialect_map_rejects_conflicting_normalized_labels(
    tmp_path: Path,
) -> None:
    """Duplicate labels with conflicting values are ambiguous and fail early."""
    mapping_path = tmp_path / "dialect_map.csv"
    mapping_path.write_text(
        "accents,dialect,dialect_detail\n"
        "American English,eng-usa,\n"
        '" american   english ",eng-can,\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Conflicting accent label"):
        CommonVoiceDataPrep._load_dialect_map(mapping_path)


def test_language_mapping_is_loaded_from_toolkit_data() -> None:
    """Language exceptions are loaded; other directory codes use ISO inference."""
    preparer = CommonVoiceDataPrep.__new__(CommonVoiceDataPrep)
    preparer._dialect_maps = {}
    preparer._language_mappings = None

    english_map = preparer._get_dialect_map("en")

    assert english_map[
        "very slight russian accent|standard american english|boston influence"
    ] == ("eng-usa", "eng-usa-rus")
    spanish_map = preparer._get_dialect_map("es")
    assert spanish_map["acento de catalanohablante nativo"] == (
        "spa-esp",
        "spa-esp-cat",
    )

    assert preparer._get_language_mapping("zh-CN") == ("cmn", "cmn-chn")
    assert preparer._get_language_mapping("zh-HK") == ("yue", "yue-hkg")
    assert preparer._get_language_mapping("zh-TW") == ("cmn", "cmn-twn")
    assert preparer._get_language_mapping("en") == ("eng", None)


def test_single_country_locale_defaults_are_loaded() -> None:
    """Single-country Common Voice locales have language and dialect defaults."""
    preparer = CommonVoiceDataPrep.__new__(CommonVoiceDataPrep)
    preparer._language_mappings = None
    expected = {
        "an": ("arg", "arg-esp"),
        "ast": ("ast", "ast-esp"),
        "gl": ("glg", "glg-esp"),
        "br": ("bre", "bre-fra"),
        "is": ("isl", "isl-isl"),
        "gv": ("glv", "glv-imn"),
        "rm-sursilv": ("roh", "roh-che"),
        "sc": ("srd", "srd-ita"),
        "sei": ("sei", "sei-mex"),
        "sk": ("slk", "slk-svk"),
        "sl": ("slv", "slv-svn"),
        "sva": ("sva", "sva-geo"),
        "xmf": ("xmf", "xmf-geo"),
        "tay": ("tay", "tay-twn"),
        "szy": ("szy", "szy-twn"),
        "ncx": ("ncx", "ncx-mex"),
        "var": ("var", "var-mex"),
        "khw": ("khw", "khw-pak"),
        "gwc": ("gwc", "gwc-pak"),
        "id": ("ind", "ind-idn"),
        "ja": ("jpn", "jpn-jpn"),
        "ka": ("kat", "kat-geo"),
        "kab": ("kab", "kab-dza"),
        "mvy": ("mvy", "mvy-pak"),
        "ko": ("kor", "kor-kor"),
        "ltg": ("ltg", "ltg-lva"),
        "lv": ("lav", "lav-lva"),
        "ba": ("bak", "bak-rus"),
        "cy": ("cym", "cym-gbr"),
        "dar": ("dar", "dar-rus"),
        "fry": ("fry", "fry-nld"),
        "kjh": ("kjh", "kjh-rus"),
        "mhr": ("mhr", "mhr-rus"),
        "mk": ("mkd", "mkd-mkd"),
        "ml": ("mal", "mal-ind"),
        "nan-tw": ("nan", "nan-twn"),
        "nb-NO": ("nob", "nob-nor"),
        "ne-NP": ("nep", "nep-npl"),
        "nn-NO": ("nno", "nno-nor"),
        "or": ("ory", "ory-ind"),
        "pa-IN": ("pan", "pan-ind"),
        "pl": ("pol", "pol-pol"),
        "qxp": ("qxp", "qxp-per"),
        "tar": ("tar", "tar-mex"),
        "te": ("tel", "tel-ind"),
        "th": ("tha", "tha-tha"),
        "tig": ("tig", "tig-eri"),
        "tk": ("tuk", "tuk-tkm"),
        "tr": ("tur", "tur-tur"),
        "tt": ("tat", "tat-rus"),
        "tw": ("twi", "twi-gha"),
        "ug": ("uig", "uig-chn"),
        "uk": ("ukr", "ukr-ukr"),
        "uz": ("uzb", "uzb-uzb"),
        "sv-SE": ("swe", "swe-swe"),
        "vi": ("vie", "vie-vnm"),
        "zu": ("zul", "zul-zaf"),
        "zza": ("zza", "zza-tur"),
        "myv": ("myv", "myv-rus"),
        "sah": ("sah", "sah-rus"),
    }

    for locale, expected_mapping in expected.items():
        assert preparer._get_language_mapping(locale) == expected_mapping


def test_locale_dialect_is_used_when_accent_mapping_is_empty() -> None:
    """Locale defaults survive missing or explicitly unmapped accent values."""
    preparer = CommonVoiceDataPrep.__new__(CommonVoiceDataPrep)
    preparer._language_mappings = None
    dialect_map = {"unmapped accent": (None, None)}

    for locale, language, dialect in (
        ("cy", "cym", "cym-gbr"),
        ("id", "ind", "ind-idn"),
        ("ja", "jpn", "jpn-jpn"),
        ("ka", "kat", "kat-geo"),
        ("kab", "kab", "kab-dza"),
        ("ko", "kor", "kor-kor"),
        ("ltg", "ltg", "ltg-lva"),
        ("lv", "lav", "lav-lva"),
        ("mk", "mkd", "mkd-mkd"),
        ("ml", "mal", "mal-ind"),
        ("nan-tw", "nan", "nan-twn"),
        ("nb-NO", "nob", "nob-nor"),
        ("ne-NP", "nep", "nep-npl"),
        ("nn-NO", "nno", "nno-nor"),
        ("or", "ory", "ory-ind"),
        ("sei", "sei", "sei-mex"),
        ("sk", "slk", "slk-svk"),
        ("sl", "slv", "slv-svn"),
        ("pa-IN", "pan", "pan-ind"),
        ("pl", "pol", "pol-pol"),
        ("qxp", "qxp", "qxp-per"),
        ("tar", "tar", "tar-mex"),
        ("te", "tel", "tel-ind"),
        ("th", "tha", "tha-tha"),
        ("tig", "tig", "tig-eri"),
        ("tk", "tuk", "tuk-tkm"),
        ("tr", "tur", "tur-tur"),
        ("tt", "tat", "tat-rus"),
        ("tw", "twi", "twi-gha"),
        ("ug", "uig", "uig-chn"),
        ("uk", "ukr", "ukr-ukr"),
        ("uz", "uzb", "uzb-uzb"),
        ("sv-SE", "swe", "swe-swe"),
        ("vi", "vie", "vie-vnm"),
        ("zu", "zul", "zul-zaf"),
        ("zza", "zza", "zza-tur"),
        ("zh-CN", "cmn", "cmn-chn"),
        ("zh-HK", "yue", "yue-hkg"),
        ("zh-TW", "cmn", "cmn-twn"),
    ):
        language_alpha3, default_dialect = preparer._get_language_mapping(locale)
        assert (language_alpha3, default_dialect) == (language, dialect)

        missing_accent = preparer._resolve_dialect(
            pd.NA, pd.NA, {}, language_alpha3, default_dialect
        )
        assert missing_accent[0] == dialect
        assert pd.isna(missing_accent[1])

        explicit_empty = preparer._resolve_dialect(
            "unmapped accent", pd.NA, dialect_map, language_alpha3, default_dialect
        )
        assert explicit_empty[0] == dialect
        assert pd.isna(explicit_empty[1])


def test_explicit_dialect_mapping_overrides_locale_default() -> None:
    """A mapped accent keeps its specific dialect instead of the locale default."""
    result = CommonVoiceDataPrep._resolve_dialect(
        "shunde accent",
        pd.NA,
        {"shunde accent": ("yue-chn", "yue-chn-shunde")},
        "yue",
        "yue-hkg",
    )

    assert result == ("yue-chn", "yue-chn-shunde")


def test_explicit_locale_directory_is_preserved(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "corpus"
    (corpus_dir / "zh-HK").mkdir(parents=True)

    preparer = CommonVoiceDataPrep(
        corpus_dir=corpus_dir,
        language="zh-HK",
        subset="train",
        output_dir=tmp_path / "output",
    )

    assert preparer.language_alpha2 == "zh-HK"


def test_empty_subset_is_marked_done_without_dataset(tmp_path: Path) -> None:
    """Header-only subsets are skipped and marked done without a dataset."""
    corpus_dir = tmp_path / "corpus"
    language_dir = corpus_dir / "en"
    (language_dir / "clips").mkdir(parents=True)
    (language_dir / "train.tsv").write_text(
        "client_id\tpath\tsentence_id\tsentence\tsentence_domain\tup_votes\t"
        "down_votes\tage\tgender\taccents\tvariant\tlocale\tsegment\n",
        encoding="utf-8",
    )
    output_dir = tmp_path / "prepared"

    preparer = CommonVoiceDataPrep(
        corpus_dir=corpus_dir,
        language="en",
        subset="train",
        output_dir=output_dir,
    )
    preparer.prepare()

    assert (output_dir / ".done").is_file()
    assert not (output_dir / "dataset.yaml").exists()
