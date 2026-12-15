"""Data preparation for the M-AILABS speech corpus."""

import csv
import logging
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path, PurePosixPath
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from jsonargparse import ArgumentParser

from ..utils import ClassInfo, HyperDataset, RecordingSet, SegmentSet
from ..utils.misc import PathLike
from ._mailabs_utils import (
    encode_mailabs_id_part,
    speaker_from_mailabs_path,
    split_mailabs_source,
)
from .data_prep import DataPrep
from .spoof_components import add_component_usage


class MAILabsDataPrep(DataPrep):
    """Prepare M-AILABS recordings and transcripts as a Hyperion dataset.

    Attributes:
        corpus_dir (Path): Root directory of the extracted M-AILABS corpus.
        output_dir (Path): Destination for the prepared HyperDataset.
        languages (Optional[Tuple[str, ...]]): Selected ISO 639-3 languages.
        speakers (Optional[Tuple[str, ...]]): Selected canonical speaker IDs.
        subset (str): ``all``, ``train``, ``dev``, or ``eval`` selection.
        split_strategy (str): ``none`` or custom source-utterance assignment.
        split_seed (int): Seed used for deterministic custom splitting.
        train_fraction (float): Fraction assigned to custom training partition.
        dev_fraction (float): Fraction assigned to custom development partition.
        use_kaldi_ids (bool): Whether to prefix segment IDs with speaker IDs.
        target_sample_freq (Optional[int]): Optional downstream sample rate.
        num_threads (int): Worker count for recording inspection.
    """

    _SUBSETS = ("all", "train", "dev", "eval")
    _SPLIT_STRATEGIES = ("none", "source_utterance")
    _LANGUAGES = {
        "de_DE": ("deu", "deu-deu"),
        "en_UK": ("eng", "eng-gbr"),
        "en_US": ("eng", "eng-usa"),
        "es_ES": ("spa", "spa-esp"),
        "fr_FR": ("fra", "fra-fra"),
        "it_IT": ("ita", "ita-ita"),
        "pl_PL": ("pol", "pol-pol"),
        "ru_RU": ("rus", "rus-rus"),
        # The released uk_UK directory means Ukrainian in Ukraine.
        "uk_UK": ("ukr", "ukr-ukr"),
    }
    _SPANISH_DIALECTS = {
        "mailabs-es_es-f-karen_savage": "spa-mex",
        "mailabs-es_es-m-victor_villarraza": "spa-arg",
    }
    _NULL_COLUMNS = (
        "spoof_method",
        "spoof_access",
        "spoof_system",
        "acoustic_system",
        "vocoder",
        "neural_codec_type",
    )

    def __init__(
        self,
        corpus_dir: PathLike,
        output_dir: PathLike,
        languages: Optional[Sequence[str]] = None,
        speakers: Optional[Sequence[str]] = None,
        subset: str = "all",
        split_strategy: str = "none",
        split_seed: int = 0,
        train_fraction: float = 0.8,
        dev_fraction: float = 0.1,
        use_kaldi_ids: bool = False,
        target_sample_freq: Optional[int] = None,
        num_threads: int = 10,
    ) -> None:
        if subset not in self._SUBSETS:
            raise ValueError(f"subset must be one of {self._SUBSETS}, got {subset!r}")
        if split_strategy not in self._SPLIT_STRATEGIES:
            raise ValueError(
                f"split_strategy must be one of {self._SPLIT_STRATEGIES}, "
                f"got {split_strategy!r}"
            )
        if subset != "all" and split_strategy == "none":
            raise ValueError(
                "subset=train/dev/eval requires split_strategy='source_utterance'"
            )
        if num_threads < 1:
            raise ValueError("num_threads must be at least 1")
        if not math.isfinite(train_fraction) or not math.isfinite(dev_fraction):
            raise ValueError("split fractions must be finite")
        if (
            train_fraction <= 0
            or dev_fraction <= 0
            or train_fraction + dev_fraction >= 1
        ):
            raise ValueError(
                "train_fraction and dev_fraction must be positive and sum to "
                "less than 1"
            )

        normalized_languages = None
        if languages is not None:
            if not languages:
                raise ValueError("languages must select at least one language")
            normalized_languages = tuple(
                sorted({self._normalize_language(language) for language in languages})
            )
        if speakers is not None and not speakers:
            raise ValueError("speakers must select at least one speaker")

        super().__init__(
            corpus_dir,
            output_dir,
            use_kaldi_ids,
            target_sample_freq,
            num_threads,
        )
        self.languages = normalized_languages
        self.speakers = None if speakers is None else tuple(sorted(set(speakers)))
        self.subset = subset
        self.split_strategy = split_strategy
        self.split_seed = int(split_seed)
        self.train_fraction = float(train_fraction)
        self.dev_fraction = float(dev_fraction)

    @staticmethod
    def dataset_name() -> str:
        """Return the registered dataset command name."""
        return "mailabs"

    @staticmethod
    def add_class_args(parser: ArgumentParser) -> None:
        """Add common and M-AILABS-specific command-line arguments.

        Args:
            parser: Parser to extend.
        """
        DataPrep.add_class_args(parser)
        parser.add_argument("--languages", nargs="+", default=None)
        parser.add_argument("--speakers", nargs="+", default=None)
        parser.add_argument("--subset", choices=MAILabsDataPrep._SUBSETS, default="all")
        parser.add_argument(
            "--split-strategy",
            choices=MAILabsDataPrep._SPLIT_STRATEGIES,
            default="none",
        )
        parser.add_argument("--split-seed", type=int, default=0)
        parser.add_argument("--train-fraction", type=float, default=0.8)
        parser.add_argument("--dev-fraction", type=float, default=0.1)

    @staticmethod
    def _normalize_language(language: str) -> str:
        """Convert an input language name or code to ISO 639-3."""
        value = str(language).strip()
        if not value:
            raise ValueError("language identifiers cannot be empty")
        try:
            normalized = DataPrep._language_to_alpha3([value]).iloc[0]
        except Exception as exc:
            raise ValueError(f"cannot normalize language {language!r}") from exc
        if pd.isna(normalized):
            raise ValueError(f"cannot normalize language {language!r}")
        return str(normalized).lower()

    @staticmethod
    def _class_info(values: Sequence[object]) -> Optional[ClassInfo]:
        """Build a deterministic class vocabulary, omitting missing values."""
        labels = sorted(
            {str(value) for value in values if not pd.isna(value) and str(value)}
        )
        if not labels:
            return None
        return ClassInfo(pd.DataFrame({"id": labels}))

    @staticmethod
    def _layout(
        metadata_path: Path, locale_dir: Path
    ) -> Tuple[str, Optional[str], str]:
        """Return voice group, optional speaker directory, and book path."""
        relative_parts = metadata_path.parent.relative_to(locale_dir).parts
        if relative_parts and relative_parts[0] == "by_book":
            relative_parts = relative_parts[1:]
        if len(relative_parts) == 3 and relative_parts[0].lower() in {
            "female",
            "male",
        }:
            voice_group, speaker_dir, _book_dir = relative_parts
            return voice_group.lower(), speaker_dir, "/".join(relative_parts)
        if len(relative_parts) == 2 and relative_parts[0].lower() in {
            "mix",
            "mixed",
        }:
            return "mix", None, "/".join(relative_parts)
        raise ValueError(
            f"Unsupported M-AILABS book layout: {metadata_path}; expected "
            "<locale>/by_book/<gender>/<speaker>/<book> or "
            "<locale>/<gender>/<speaker>/<book>"
        )

    @classmethod
    def _book_id(cls, locale: str, book_path: str) -> str:
        """Build a stable corpus-prefixed book identifier."""
        parts = [encode_mailabs_id_part(part.lower()) for part in book_path.split("/")]
        return "mailabs-{}-{}".format(
            encode_mailabs_id_part(locale.lower()), "-".join(parts)
        )

    @classmethod
    def _read_book(
        cls, metadata_path: Path, locale_dir: Path
    ) -> List[Dict[str, object]]:
        """Parse one book's released transcript table."""
        _voice_group, _speaker_dir, book_path = cls._layout(metadata_path, locale_dir)
        locale = locale_dir.name
        language, default_dialect = cls._LANGUAGES[locale]
        rows: List[Dict[str, object]] = []
        seen_stems = set()
        csv.field_size_limit(max(csv.field_size_limit(), 10_000_000))
        with metadata_path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, delimiter="|", quoting=csv.QUOTE_NONE)
            for line_num, fields in enumerate(reader, start=1):
                if not fields or fields == [""]:
                    continue
                if len(fields) != 3:
                    raise ValueError(
                        f"{metadata_path}:{line_num}: expected 3 pipe-delimited "
                        "fields, "
                        f"found {len(fields)}"
                    )
                stem, transcript, transcript_normalized = fields
                stem = stem.strip()
                stem_path = PurePosixPath(stem)
                if (
                    not stem
                    or stem_path.is_absolute()
                    or len(stem_path.parts) != 1
                    or stem_path.suffix
                    or stem in {".", ".."}
                ):
                    raise ValueError(
                        f"{metadata_path}:{line_num}: invalid audio filename {stem!r}"
                    )
                if stem in seen_stems:
                    raise ValueError(
                        f"{metadata_path}:{line_num}: duplicate filename stem {stem!r}"
                    )
                seen_stems.add(stem)
                source_relative = (
                    metadata_path.parent / "wavs" / f"{stem}.wav"
                ).relative_to(locale_dir.parent)
                source_id = source_relative.as_posix()
                segment_id = "mailabs-{}-{}".format(
                    encode_mailabs_id_part(locale.lower()),
                    encode_mailabs_id_part(stem),
                )
                speaker, gender = speaker_from_mailabs_path(source_id)
                dialect = cls._SPANISH_DIALECTS.get(speaker, default_dialect)
                rows.append(
                    {
                        "id": segment_id,
                        "storage_path": str(
                            (locale_dir.parent / source_relative).resolve()
                        ),
                        "source_utterance_id": source_id,
                        "speaker": speaker,
                        "gender": gender,
                        "language": language,
                        "dialect": dialect,
                        "book": cls._book_id(locale, book_path),
                        "transcript": transcript,
                        "transcript_normalized": transcript_normalized,
                    }
                )
        return rows

    def _discover_records(self) -> Tuple[pd.DataFrame, Tuple[str, ...]]:
        """Discover supported metadata files, parse them, and skip missing WAVs."""
        if not self.corpus_dir.is_dir():
            raise FileNotFoundError(
                f"M-AILABS corpus directory is missing: {self.corpus_dir}"
            )
        locale_dirs = sorted(
            path
            for path in self.corpus_dir.iterdir()
            if path.is_dir() and not path.name.startswith("._")
        )
        if not locale_dirs:
            raise FileNotFoundError(
                f"No locale directories found under {self.corpus_dir}"
            )

        records: List[Dict[str, object]] = []
        speakers = set()
        missing = []
        seen_source_paths = set()
        seen_segment_ids = set()
        corpus_root = self.corpus_dir.resolve()
        for locale_dir in locale_dirs:
            if locale_dir.name not in self._LANGUAGES:
                continue
            metadata_paths = set(locale_dir.glob("by_book/*/*/*/metadata.csv"))
            metadata_paths.update(locale_dir.glob("by_book/mix/*/metadata.csv"))
            metadata_paths.update(locale_dir.glob("*/*/*/metadata.csv"))
            metadata_paths.update(locale_dir.glob("mix/*/metadata.csv"))
            for metadata_path in sorted(metadata_paths):
                if any(part.startswith("._") for part in metadata_path.parts):
                    continue
                for row in self._read_book(metadata_path, locale_dir):
                    source_id = str(row["source_utterance_id"])
                    segment_id = str(row["id"])
                    if source_id in seen_source_paths:
                        raise ValueError(f"Duplicate M-AILABS source path: {source_id}")
                    if segment_id in seen_segment_ids:
                        raise ValueError(f"Duplicate M-AILABS segment ID: {segment_id}")
                    seen_source_paths.add(source_id)
                    seen_segment_ids.add(segment_id)
                    if row["speaker"] is not None:
                        speakers.add(str(row["speaker"]))
                    source_path = Path(str(row["storage_path"]))
                    try:
                        source_path.resolve().relative_to(corpus_root)
                    except ValueError as exc:
                        raise ValueError(
                            "M-AILABS audio path resolves outside corpus root: "
                            f"{source_path}"
                        ) from exc
                    if not source_path.is_file():
                        missing.append(str(row["source_utterance_id"]))
                        continue
                    records.append(row)

        if missing:
            logging.warning(
                "Skipping %d M-AILABS metadata rows with missing WAV files. "
                "Examples: %s",
                len(missing),
                missing[:10],
            )
        if not records:
            raise ValueError(
                f"No usable M-AILABS recordings found under {self.corpus_dir}"
            )
        frame = pd.DataFrame(records)
        return frame.sort_values("id", kind="stable").reset_index(drop=True), tuple(
            sorted(speakers)
        )

    def _select_records(
        self, records: pd.DataFrame, available_speakers: Tuple[str, ...]
    ) -> pd.DataFrame:
        """Apply requested language, speaker, and partition selections."""
        available_languages = tuple(sorted(records.language.unique()))
        if self.languages is not None:
            unknown = sorted(set(self.languages) - set(available_languages))
            if unknown:
                raise ValueError(
                    f"Unknown M-AILABS languages {unknown}; available ISO 639-3 codes: "
                    f"{list(available_languages)}"
                )
        if self.speakers is not None:
            unknown = sorted(set(self.speakers) - set(available_speakers))
            if unknown:
                raise ValueError(
                    f"Unknown M-AILABS speaker IDs {unknown}; use canonical IDs "
                    "such as "
                    "mailabs-en_us-f-judy_bieber"
                )

        frame = records.copy()
        if self.split_strategy == "none":
            frame["subset"] = "all"
        else:
            frame["subset"] = frame.source_utterance_id.map(
                lambda source_id: split_mailabs_source(
                    source_id,
                    self.split_seed,
                    self.train_fraction,
                    self.dev_fraction,
                )
            )
        if self.languages is not None:
            frame = frame.loc[frame.language.isin(self.languages)]
        if self.speakers is not None:
            frame = frame.loc[frame.speaker.isin(self.speakers)]
        if self.subset != "all":
            frame = frame.loc[frame.subset == self.subset]
        if frame.empty:
            raise ValueError("No M-AILABS recordings remain after selection")
        return frame.reset_index(drop=True)

    def _inspect_recordings(self, recordings: RecordingSet) -> None:
        """Read native sample rates and durations with the shared thread helper."""
        workers = min(self.num_threads, len(recordings))
        chunks = np.array_split(recordings.index.to_numpy(), workers)
        futures = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for ids in chunks:
                part = RecordingSet(recordings.df.loc[ids].reset_index(drop=True))
                futures.append(pool.submit(RecordingSet._get_durations, part, 1, 1))
            results = [future.result() for future in as_completed(futures)]
        inspected = {
            recording_id: (sample_freq, duration)
            for ids, sample_freqs, durations in results
            for recording_id, sample_freq, duration in zip(ids, sample_freqs, durations)
        }
        if set(inspected) != set(recordings.index):
            missing = sorted(set(recordings.index) - set(inspected))
            raise RuntimeError(f"Audio inspection missed recording IDs: {missing[:10]}")
        recordings["sample_freq"] = [inspected[key][0] for key in recordings.index]
        recordings["duration"] = [inspected[key][1] for key in recordings.index]

    def _prepare(self) -> None:
        """Create and save M-AILABS recording, segment, and class tables."""
        discovered, available_speakers = self._discover_records()
        selected = self._select_records(discovered, available_speakers)
        if self.use_kaldi_ids and selected.speaker.isna().any():
            count = int(selected.speaker.isna().sum())
            raise ValueError(
                "--use-kaldi-ids requires known speaker IDs; "
                f"{count} selected mixed-reader recordings have unknown speakers"
            )
        if self.use_kaldi_ids:
            selected["id"] = selected.apply(
                lambda row: f"{row.speaker}-{row.id}", axis=1
            )

        recordings = RecordingSet(selected[["id", "storage_path"]].copy())
        recordings.sort()
        try:
            self._inspect_recordings(recordings)
        except Exception as exc:
            raise RuntimeError(f"Failed to inspect M-AILABS audio: {exc}") from exc
        if recordings.duration.isna().any() or recordings.sample_freq.isna().any():
            raise RuntimeError(
                "Audio inspection returned missing duration or sample rate"
            )
        if self.target_sample_freq is not None:
            recordings["target_sample_freq"] = self.target_sample_freq

        selected = selected.set_index("id").loc[recordings.index].reset_index()
        recording_frame = recordings.df
        selected["duration"] = recording_frame.duration.to_numpy(dtype=float)
        selected["original_bandwidth"] = (
            recording_frame.sample_freq.astype(float).to_numpy() / 2
        )
        selected["dataset"] = self.dataset_name()
        selected["corpusid"] = self.dataset_name()
        selected["spoof_det"] = "bonafide"
        selected["vocoder_resynth"] = "N"
        selected["neural_codec_resynth"] = "N"
        for column in self._NULL_COLUMNS:
            selected[column] = pd.Series(pd.NA, index=selected.index, dtype="string")

        segment_columns = [
            "id",
            "duration",
            "dataset",
            "corpusid",
            "subset",
            "language",
            "dialect",
            "speaker",
            "gender",
            "book",
            "transcript",
            "transcript_normalized",
            "source_utterance_id",
            "original_bandwidth",
            "spoof_det",
            "spoof_method",
            "spoof_access",
            "spoof_system",
            "acoustic_system",
            "vocoder",
            "vocoder_resynth",
            "neural_codec_resynth",
            "neural_codec_type",
        ]
        segments = SegmentSet(selected[segment_columns].copy())
        segments.sort()

        classes: Dict[str, ClassInfo] = {}
        for column in (
            "speaker",
            "gender",
            "language",
            "dialect",
            "book",
            "spoof_det",
            "vocoder_resynth",
            "neural_codec_resynth",
        ):
            class_info = self._class_info(segments[column].tolist())
            if class_info is not None:
                classes[column] = class_info
        classes.update(
            add_component_usage(segments, vocoder_default="N", neural_codec_default="N")
        )
        dataset = HyperDataset(
            segments,
            classes=classes,
            recordings=recordings,
            sparse_trials=False,
        )
        dataset.save(self.output_dir)
        logging.info(
            "Prepared %d M-AILABS segments; speakers=%d unknown_speakers=%d "
            "languages=%s books=%d subsets=%s",
            len(segments),
            segments.df.speaker.nunique(dropna=True),
            int(segments.df.speaker.isna().sum()),
            sorted(segments.df.language.unique()),
            segments.df.book.nunique(),
            dict(Counter(segments.df.subset)),
        )
