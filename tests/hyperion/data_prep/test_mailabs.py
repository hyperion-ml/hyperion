"""Synthetic tests for the M-AILABS data preparation class."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from hyperion.data_prep import MAILabsDataPrep, MLAADDataPrep
from hyperion.data_prep.data_prep import DataPrep
from hyperion.utils import HyperDataset


def _write_wav(path: Path, sample_rate: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.zeros(sample_rate // 10, dtype=np.float32), sample_rate)


def _write_book(
    root: Path,
    relative_book: str,
    stem: str,
    transcript: str,
    normalized: str,
    sample_rate: int = 16000,
    write_audio: bool = True,
) -> str:
    book_dir = root / relative_book
    if write_audio:
        _write_wav(book_dir / "wavs" / f"{stem}.wav", sample_rate)
    metadata = book_dir / "metadata.csv"
    metadata.parent.mkdir(parents=True, exist_ok=True)
    with metadata.open("a", encoding="utf-8", newline="") as stream:
        stream.write(f"{stem}|{transcript}|{normalized}\n")
    return (Path(relative_book) / "wavs" / f"{stem}.wav").as_posix()


@pytest.fixture
def mailabs_corpus(tmp_path: Path) -> Path:
    root = tmp_path / "M-AILABS"
    (
        root
        / "en_US"
        / "by_book"
        / "female"
        / "judy_bieber"
        / "ozma_of_oz"
        / "metadata.csv"
    ).write_text("", encoding="utf-8")
    _write_book(
        root,
        "en_US/by_book/female/judy_bieber/ozma_of_oz",
        "ozma_01_f000001",
        'A "quoted" transcript.',
        'A "quoted" normalized transcript.',
        sample_rate=22050,
    )
    _write_book(
        root,
        "es_ES/by_book/female/karen_savage/don_quijote",
        "quijote_01_f000001",
        "¿Cómo está?",
        "¿Cómo está?",
    )
    _write_book(
        root,
        "es_ES/by_book/male/victor_villarraza/relatos",
        "relatos_01_m000001",
        "Hola.",
        "Hola.",
    )
    _write_book(
        root,
        "fr_FR/female/ezwa/la_mare_au_diable",
        "la_mare_au_diable_05_f000038",
        "Il était là.",
        "Il était là.",
    )
    _write_book(
        root,
        "fr_FR/mix/sous_les_mers",
        "sous_les_mers_1_01_f000001",
        "Texte mixte.",
        "Texte mixte.",
    )
    _write_book(
        root,
        "uk_UK/by_book/male/example_reader/example_book",
        "example_01_m000001",
        "Текст.",
        "Текст.",
    )
    _write_book(
        root,
        "en_UK/by_book/female/elizabeth_klett/example_book",
        "missing_01_f000001",
        "A documented missing file.",
        "A documented missing file.",
        write_audio=False,
    )
    return root


def _prepare(root: Path, output: Path, **kwargs) -> HyperDataset:
    prep = MAILabsDataPrep(root, output, num_threads=1, **kwargs)
    prep.prepare()
    return HyperDataset.load(output, lazy=False)


def test_mailabs_is_registered() -> None:
    assert DataPrep.registry["mailabs"] is MAILabsDataPrep


def test_mailabs_layout_metadata_dialects_and_native_bandwidth(
    mailabs_corpus: Path, tmp_path: Path
) -> None:
    dataset = _prepare(mailabs_corpus, tmp_path / "prepared", target_sample_freq=8000)
    segments = dataset.segments().df
    recordings = dataset.recordings().df

    assert len(segments) == len(recordings) == 6
    assert "locale" not in segments
    assert "original_speaker" not in segments
    assert "source_file" not in segments
    english = segments.loc[segments.language == "eng"].iloc[0]
    assert english.transcript == 'A "quoted" transcript.'
    assert english.transcript_normalized == 'A "quoted" normalized transcript.'
    assert english.dialect == "eng-usa"
    assert english.original_bandwidth == 11025
    assert recordings.loc[english.name, "target_sample_freq"] == 8000

    spanish = segments.loc[segments.language == "spa"]
    assert set(spanish.dialect) == {"spa-mex", "spa-arg"}
    french = segments.loc[segments.language == "fra"]
    mix = french.loc[french.speaker.isna()].iloc[0]
    assert pd.isna(mix.gender)
    assert (
        mix.source_utterance_id
        == "fr_FR/mix/sous_les_mers/wavs/sous_les_mers_1_01_f000001.wav"
    )
    ukrainian = segments.loc[segments.language == "ukr"].iloc[0]
    assert ukrainian.dialect == "ukr-ukr"
    assert set(segments.spoof_det) == {"bonafide"}
    assert set(segments.vocoder_resynth) == {"N"}
    assert set(segments.neural_codec_resynth) == {"N"}
    assert pd.isna(segments.spoof_method).all()
    assert set(dataset.classes_keys()) >= {
        "speaker",
        "gender",
        "language",
        "dialect",
        "spoof_det",
    }


def test_mailabs_missing_audio_is_skipped(mailabs_corpus: Path, tmp_path: Path) -> None:
    dataset = _prepare(mailabs_corpus, tmp_path / "prepared")
    assert len(dataset.segments()) == 6
    assert (
        not dataset.segments().df.source_utterance_id.str.contains("missing_01").any()
    )


def test_mailabs_filters_preserve_ids_and_custom_split_matches_mlaad(
    mailabs_corpus: Path, tmp_path: Path
) -> None:
    all_data = _prepare(
        mailabs_corpus,
        tmp_path / "all",
        split_strategy="source_utterance",
        split_seed=7,
        train_fraction=0.6,
        dev_fraction=0.2,
    )
    english = _prepare(mailabs_corpus, tmp_path / "english", languages=["eng"])
    all_segments = all_data.segments().df
    english_segments = english.segments().df
    common = set(english_segments.index) & set(all_segments.index)
    assert common == set(english_segments.index)
    row = all_segments.iloc[0]
    assert row.subset == MLAADDataPrep._split_for_source(
        row.source_utterance_id, 7, 0.6, 0.2
    )
    assert row.id.startswith("mailabs-")


def test_mailabs_rejects_unknown_speaker_filter(
    mailabs_corpus: Path, tmp_path: Path
) -> None:
    prep = MAILabsDataPrep(
        mailabs_corpus,
        tmp_path / "prepared",
        speakers=["mailabs-en_us-f-unknown_reader"],
    )
    with pytest.raises(ValueError, match="Unknown M-AILABS speaker IDs"):
        prep._prepare()


def test_mailabs_kaldi_ids_require_known_speakers(
    mailabs_corpus: Path, tmp_path: Path
) -> None:
    prep = MAILabsDataPrep(mailabs_corpus, tmp_path / "prepared", use_kaldi_ids=True)
    with pytest.raises(ValueError, match="mixed-reader recordings"):
        prep._prepare()

    dataset = _prepare(
        mailabs_corpus,
        tmp_path / "known-speaker",
        speakers=["mailabs-en_us-f-judy_bieber"],
        use_kaldi_ids=True,
    )
    segment_id = dataset.segments().index[0]
    assert segment_id.startswith("mailabs-en_us-f-judy_bieber-mailabs-en_us-")


def test_mailabs_rejects_invalid_split_configuration(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="requires split_strategy"):
        MAILabsDataPrep(tmp_path, tmp_path / "out", subset="train")
    with pytest.raises(ValueError, match="sum to less than 1"):
        MAILabsDataPrep(
            tmp_path,
            tmp_path / "out2",
            split_strategy="source_utterance",
            train_fraction=0.8,
            dev_fraction=0.2,
        )


def test_mlaad_speaker_helper_supports_both_mailabs_layouts() -> None:
    assert MLAADDataPrep._speaker_from_mailabs_path(
        "en_US/by_book/female/judy_bieber/book/wavs/sample.wav"
    ) == ("mailabs-en_us-f-judy_bieber", "f")
    assert MLAADDataPrep._speaker_from_mailabs_path(
        "fr_FR/female/ezwa/book/wavs/sample.wav"
    ) == ("mailabs-fr_fr-f-ezwa", "f")
    assert MLAADDataPrep._speaker_from_reference(
        "fr_FR/female/ezwa/book/wavs/sample.wav"
    ) == ("mailabs-fr_fr-f-ezwa", "f")
    assert MLAADDataPrep._speaker_from_mailabs_path(
        "fr_FR/mix/book/wavs/sample.wav"
    ) == (None, None)
