"""Data preparation for the MLAAD multilingual spoofing corpus."""

import csv
import logging
import math
import re
from collections import Counter, defaultdict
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


class MLAADDataPrep(DataPrep):
    """Prepare MLAAD TTS and Griffin-Lim audio as a Hyperion dataset.

    The released MLAAD files are all distributed as fake audio. Under the
    Hyperion spoof-detection interpretation, TTS is spoof and Griffin-Lim
    resynthesis is bonafide, with its reconstruction method retained in
    metadata. M-AILABS originals are linked by source ID but are prepared by
    their own data preparation class.

    Attributes:
        corpus_dir (Path): Root of the extracted MLAAD release.
        output_dir (Path): Destination for the HyperDataset bundle.
        subset (str): ``all``, ``train``, ``dev``, or ``eval`` selection.
        languages (Optional[Tuple[str, ...]]): Normalized output languages.
        systems (Optional[Tuple[str, ...]]): Selected source model directories.
        components (Tuple[str, ...]): Selected ``tts`` and/or ``griffin_lim``.
        split_strategy (str): ``none`` or custom source-utterance assignment.
        split_seed (int): Seed included in deterministic split hashing.
        train_fraction (float): Fraction assigned to custom train partition.
        dev_fraction (float): Fraction assigned to custom dev partition.
        use_kaldi_ids (bool): Whether known speaker IDs prefix utterance IDs.
        target_sample_freq (Optional[int]): Optional downstream sample rate.
        num_threads (int): Workers used to inspect audio recordings.
    """

    _SUBSETS = ("all", "train", "dev", "eval")
    _SPLIT_STRATEGIES = ("none", "source_utterance")
    _COMPONENTS = ("tts", "griffin_lim")
    _REQUIRED_COLUMNS = (
        "path",
        "original_file",
        "language",
        "is_original_language",
        "duration",
        "training_data",
        "model_name",
        "architecture",
        "transcript",
    )
    _SOURCE_LANGUAGE_ALIASES = {
        "zh-cn": "zho",
        "zh": "zho",
    }
    _NULL_STRINGS = {"", "-", "n/a", "na"}
    # Architecture-family labels; exact source checkpoints stay in deepfake_model.
    _ACOUSTIC_SYSTEMS = {
        "gradtts": "Grad-TTS",
        "grad-tts": "Grad-TTS",
        "fastpitch": "FastPitch",
        "fast_pitch": "FastPitch",
        "glow-tts": "Glow-TTS",
        "tacotron2": "Tacotron2",
        "tacotron2-dca": "Tacotron2",
        "tacotron2-ddc": "Tacotron2",
        "tacotron2-ddc-gst": "Tacotron2",
        "tacotron2-ddc_ph": "Tacotron2",
        "tacotron-ddc": "Tacotron",
        "vits": "VITS",
        "vits-female": "VITS",
        "vits-male": "VITS",
        "vits-neon": "VITS",
        "vits--neon": "VITS",
        "bark": "Bark",
        "suno/bark": "Bark",
        "suno/bark-small": "Bark",
        "microsoft/speecht5_tts": "SpeechT5",
        "e2-tts": "E2-TTS",
        "f5-tts": "F5-TTS",
        "neural_hmm": "NeuralHMM",
        "speedy-speech": "SpeedySpeech",
        "optispeech": "OptiSpeech",
        "overflow": "Overflow",
        "kokoro": "Kokoro",
        "jenny": "Jenny",
        "parler_tts_large_v1": "Parler-TTS",
        "parler_tts_mini_v0.1": "Parler-TTS",
        "parler_tts_mini_v1": "Parler-TTS",
        "llasa-1b": "Llasa",
        "llasa-1b-multilingual": "Llasa",
        "llasa-3b": "Llasa",
        "llasa-8b": "Llasa",
        "spark-tts-0.5b": "Spark-TTS",
        "tortoise-v2": "Tortoise",
        "zonostts-v0.1": "ZonosTTS",
        "orpheus-tts-0.1-finetune": "Orpheus-TTS",
        "capacitron-t2-c50": "Capacitron",
        "xtts_v1.1": "XTTS-v1",
        "xtts_v2": "XTTS-v2",
    }
    _FLAG_VALUES = {
        "true": True,
        "false": False,
        "1": True,
        "0": False,
        "yes": True,
        "no": False,
    }

    @classmethod
    def _normalize_acoustic_system(cls, architecture: str) -> str:
        """Normalize known MLAAD architectures while preserving unknown names.

        Args:
            architecture: Architecture label from released metadata.

        Returns:
            Normalized model-family label.
        """
        key = architecture.strip().lower()
        if key.startswith("facebook/mms-tts-"):
            return "MMS-TTS"
        return cls._ACOUSTIC_SYSTEMS.get(key, architecture)

    def __init__(
        self,
        corpus_dir: PathLike,
        output_dir: PathLike,
        languages: Optional[Sequence[str]] = None,
        systems: Optional[Sequence[str]] = None,
        components: Optional[Sequence[str]] = None,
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
                "train_fraction and dev_fraction must be positive and sum to less than 1"
            )

        selected_components = (
            self._COMPONENTS if components is None else tuple(components)
        )
        if not selected_components:
            raise ValueError("components must select at least one MLAAD component")
        unknown_components = sorted(set(selected_components) - set(self._COMPONENTS))
        if unknown_components:
            raise ValueError(
                f"unknown components {unknown_components}; expected {self._COMPONENTS}"
            )

        normalized_languages = None
        if languages is not None:
            if not languages:
                raise ValueError("languages must select at least one language")
            normalized_languages = tuple(
                sorted({self._normalize_language(language) for language in languages})
            )
        if systems is not None and not systems:
            raise ValueError("systems must select at least one model directory")

        super().__init__(
            corpus_dir,
            output_dir,
            use_kaldi_ids,
            target_sample_freq,
            num_threads,
        )
        self.languages = normalized_languages
        self.systems = None if systems is None else tuple(sorted(set(systems)))
        self.components = tuple(
            component
            for component in self._COMPONENTS
            if component in selected_components
        )
        self.subset = subset
        self.split_strategy = split_strategy
        self.split_seed = int(split_seed)
        self.train_fraction = float(train_fraction)
        self.dev_fraction = float(dev_fraction)

    @staticmethod
    def dataset_name() -> str:
        """Return the registered CLI dataset name."""
        return "mlaad"

    @staticmethod
    def add_class_args(parser: ArgumentParser) -> None:
        """Add common and MLAAD-specific command-line arguments.

        Args:
            parser: Parser to extend.
        """
        DataPrep.add_class_args(parser)
        parser.add_argument("--languages", nargs="+", default=None)
        parser.add_argument("--systems", nargs="+", default=None)
        parser.add_argument(
            "--components",
            nargs="+",
            choices=MLAADDataPrep._COMPONENTS,
            default=list(MLAADDataPrep._COMPONENTS),
        )
        parser.add_argument("--subset", choices=MLAADDataPrep._SUBSETS, default="all")
        parser.add_argument(
            "--split-strategy",
            choices=MLAADDataPrep._SPLIT_STRATEGIES,
            default="none",
        )
        parser.add_argument("--split-seed", type=int, default=0)
        parser.add_argument("--train-fraction", type=float, default=0.8)
        parser.add_argument("--dev-fraction", type=float, default=0.1)

    @staticmethod
    def _normalize_language(language: str) -> str:
        """Convert a source language code or name to ISO 639-3.

        Args:
            language: Source language code or language name.

        Returns:
            Lowercase ISO 639-3 code.
        """
        value = str(language).strip().lower().replace("_", "-")
        if not value:
            raise ValueError("language identifiers cannot be empty")
        if value in MLAADDataPrep._SOURCE_LANGUAGE_ALIASES:
            return MLAADDataPrep._SOURCE_LANGUAGE_ALIASES[value]
        try:
            result = DataPrep._language_to_alpha3([value]).iloc[0]
        except Exception as exc:
            raise ValueError(f"cannot normalize MLAAD language {language!r}") from exc
        if pd.isna(result):
            raise ValueError(f"cannot normalize MLAAD language {language!r}")
        return str(result).lower()

    @classmethod
    def _parse_language_flag(cls, value: str, path: Path, line: int) -> bool:
        """Parse a released source-language flag strictly."""
        normalized = value.strip().lower()
        if normalized not in cls._FLAG_VALUES:
            raise ValueError(
                f"{path}:{line}: invalid is_original_language value {value!r}"
            )
        return cls._FLAG_VALUES[normalized]

    @staticmethod
    def _clean_optional(value: Optional[str]) -> Optional[str]:
        """Normalize empty metadata values while preserving literal ``none``."""
        if value is None:
            return None
        value = value.strip()
        return None if value.lower() in MLAADDataPrep._NULL_STRINGS else value

    @staticmethod
    def _canonical_relative_path(value: str, field: str, path: Path, line: int) -> str:
        """Validate and normalize a corpus-relative POSIX path."""
        normalized = value.strip().replace("\\", "/")
        pure_path = PurePosixPath(normalized)
        if not normalized or pure_path.is_absolute() or ".." in pure_path.parts:
            raise ValueError(
                f"{path}:{line}: {field} must be a safe relative path, got {value!r}"
            )
        parts = [part for part in pure_path.parts if part not in {"", "."}]
        if not parts:
            raise ValueError(f"{path}:{line}: {field} cannot be empty")
        return PurePosixPath(*parts).as_posix()

    @staticmethod
    def _legalize_path_component(value: str) -> str:
        """Apply the filename sanitization used by the released corpus copy."""
        return re.sub(r"[^A-Za-z0-9_.-]", "_", value)

    @staticmethod
    def _encode_id_part(value: str) -> str:
        """Percent-encode a path component for stable table IDs."""
        return encode_mailabs_id_part(value)

    @classmethod
    def _segment_id(cls, language_dir: str, system_dir: str, stem: str) -> str:
        """Build a stable corpus-prefixed ID independent of selection/split."""
        return "mlaad-{}-{}-{}".format(
            cls._encode_id_part(language_dir),
            cls._encode_id_part(system_dir),
            cls._encode_id_part(stem),
        )

    @staticmethod
    def _split_for_source(
        source_utterance_id: str,
        seed: int,
        train_fraction: float,
        dev_fraction: float,
    ) -> str:
        """Assign an utterance deterministically by SHA-256 threshold.

        The hashed bytes are UTF-8 for ``"<seed>\0<source_utterance_id>"``.
        The first eight digest bytes are interpreted as an unsigned big-endian
        integer and mapped to ``[0, 1)``. M-AILABS uses the same shared helper.
        """
        return split_mailabs_source(
            source_utterance_id, seed, train_fraction, dev_fraction
        )

    @staticmethod
    def _speaker_from_mailabs_path(
        source_utterance_id: str,
    ) -> Tuple[Optional[str], Optional[str]]:
        """Extract a known M-AILABS speaker from either released layout."""
        return speaker_from_mailabs_path(source_utterance_id)

    @classmethod
    def _speaker_from_reference(
        cls, reference_speaker: Optional[str]
    ) -> Tuple[Optional[str], Optional[str]]:
        """Normalize a later-release TTS reference into speaker/gender labels."""
        reference = cls._clean_optional(reference_speaker)
        if reference is None:
            return None, None
        normalized = reference.replace("\\", "/")
        path_parts = PurePosixPath(normalized).parts
        markers = {"by_book", "female", "male", "mix", "mixed"}
        marker = next(
            (index for index, part in enumerate(path_parts) if part in markers), None
        )
        if marker is not None and marker > 0:
            relative = PurePosixPath(*path_parts[marker - 1 :]).as_posix()
            return cls._speaker_from_mailabs_path(relative)
        identity = cls._encode_id_part(reference.strip().lower())
        return f"mlaad-reference-{identity}", None

    @staticmethod
    def _parse_optional_float(
        value: Optional[str], path: Path, line: int
    ) -> Optional[float]:
        """Parse optional released duration metadata."""
        cleaned = MLAADDataPrep._clean_optional(value)
        if cleaned is None:
            return None
        try:
            result = float(cleaned)
        except ValueError as exc:
            raise ValueError(f"{path}:{line}: invalid duration {value!r}") from exc
        if not math.isfinite(result) or result < 0:
            raise ValueError(f"{path}:{line}: invalid duration {value!r}")
        return result

    def _read_metadata_file(
        self, metadata_path: Path, language_dir: str, system_dir: str
    ) -> List[Dict[str, object]]:
        """Read one metadata file with literal quotes treated as transcript text."""
        if not metadata_path.is_file():
            raise FileNotFoundError(
                f"Required MLAAD metadata is missing: {metadata_path}"
            )
        expected_parent = PurePosixPath("fake", language_dir, system_dir).as_posix()
        records: List[Dict[str, object]] = []
        seen_paths = set()
        model_names = set()
        architectures = set()
        # MLAAD transcripts can be longer than csv's small default field limit.
        csv.field_size_limit(max(csv.field_size_limit(), 10_000_000))
        with metadata_path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream, delimiter="|", quoting=csv.QUOTE_NONE)
            if reader.fieldnames is None:
                raise ValueError(f"{metadata_path}: missing metadata header")
            if len(reader.fieldnames) != len(set(reader.fieldnames)):
                raise ValueError(f"{metadata_path}: duplicate metadata columns")
            missing_columns = sorted(
                set(self._REQUIRED_COLUMNS) - set(reader.fieldnames)
            )
            if missing_columns:
                raise ValueError(
                    f"{metadata_path}: missing required columns {missing_columns}"
                )
            for line_num, row in enumerate(reader, start=2):
                if None in row or any(value is None for value in row.values()):
                    raise ValueError(
                        f"{metadata_path}:{line_num}: malformed pipe-delimited row"
                    )
                audio_relative = self._canonical_relative_path(
                    row["path"], "path", metadata_path, line_num
                )
                source_relative = self._canonical_relative_path(
                    row["original_file"], "original_file", metadata_path, line_num
                )
                audio_parts = PurePosixPath(audio_relative).parts
                audio_parent = PurePosixPath(*audio_parts[:-1]).as_posix()
                sanitized_parent = PurePosixPath(
                    *(self._legalize_path_component(part) for part in audio_parts[:-1])
                ).as_posix()
                if sanitized_parent != expected_parent:
                    raise ValueError(
                        f"{metadata_path}:{line_num}: path belongs to {audio_parent!r} "
                        f"(sanitized: {sanitized_parent!r}), "
                        f"expected {expected_parent!r}"
                    )
                # The local MLAAD copy was passed through to_legal.py, which
                # replaces every non-ASCII alphanumeric/._- character in
                # directory and file names with underscores. Metadata retains
                # the original names, so map the validated path to that layout.
                audio_relative = PurePosixPath(
                    expected_parent,
                    self._legalize_path_component(audio_parts[-1]),
                ).as_posix()
                if PurePosixPath(audio_relative).suffix.lower() != ".wav":
                    raise ValueError(
                        f"{metadata_path}:{line_num}: expected a WAV path, got {audio_relative!r}"
                    )
                if audio_relative in seen_paths:
                    raise ValueError(
                        f"{metadata_path}:{line_num}: duplicate audio path {audio_relative!r}"
                    )
                seen_paths.add(audio_relative)

                language_raw = row["language"].strip()
                if not language_raw:
                    raise ValueError(f"{metadata_path}:{line_num}: empty language")
                language = self._normalize_language(language_raw)
                stem = PurePosixPath(audio_relative).stem
                segment_id = self._segment_id(language_dir, system_dir, stem)
                architecture = self._clean_optional(row["architecture"])
                model_name = self._clean_optional(row["model_name"])
                if architecture is None or model_name is None:
                    raise ValueError(
                        f"{metadata_path}:{line_num}: model_name and architecture are required"
                    )
                model_names.add(model_name)
                architectures.add(architecture)
                component = (
                    "griffin_lim"
                    if system_dir.lower() == "griffin_lim"
                    or architecture.lower() == "griffin_lim"
                    or model_name.lower().rsplit("/", 1)[-1] == "griffin_lim"
                    else "tts"
                )
                reference = row.get("reference_speaker")
                if component == "griffin_lim":
                    speaker, gender = self._speaker_from_mailabs_path(source_relative)
                else:
                    speaker, gender = self._speaker_from_reference(reference)
                records.append(
                    {
                        "id": segment_id,
                        "audio_relative": audio_relative,
                        "language_dir": language_dir,
                        "system_dir": system_dir,
                        "language": language,
                        "component": component,
                        "source_utterance_id": source_relative,
                        "is_original_language": self._parse_language_flag(
                            row["is_original_language"], metadata_path, line_num
                        ),
                        "metadata_duration": self._parse_optional_float(
                            row["duration"], metadata_path, line_num
                        ),
                        "training_data": self._clean_optional(row["training_data"]),
                        "model_name": model_name,
                        "acoustic_system": (
                            None
                            if component == "griffin_lim"
                            else self._normalize_acoustic_system(architecture)
                        ),
                        "transcript": row["transcript"],
                        "speaker": speaker,
                        "gender": gender,
                    }
                )
        if len(model_names) > 1 or len(architectures) > 1:
            raise ValueError(
                f"{metadata_path}: inconsistent model metadata; "
                f"model_name={sorted(model_names)}, architecture={sorted(architectures)}"
            )
        return records

    def _discover_metadata(self) -> Tuple[List[Dict[str, object]], set[str]]:
        """Read all language/system metadata and audit WAV references."""
        fake_dir = self.corpus_dir / "fake"
        if not fake_dir.is_dir():
            raise FileNotFoundError(f"MLAAD fake directory is missing: {fake_dir}")

        records: List[Dict[str, object]] = []
        all_systems = set()
        referenced_by_dir: Dict[Path, set[str]] = defaultdict(set)
        model_dirs = sorted(
            model_dir
            for language_dir in fake_dir.iterdir()
            if language_dir.is_dir()
            for model_dir in language_dir.iterdir()
            if model_dir.is_dir()
        )
        if not model_dirs:
            raise FileNotFoundError(
                f"No MLAAD language/model directories found under {fake_dir}"
            )

        for audio_dir in model_dirs:
            language_dir = audio_dir.parent.name
            system_dir = audio_dir.name
            metadata_path = audio_dir / "meta.csv"
            if not metadata_path.is_file():
                wavs = list(audio_dir.glob("*.wav"))
                if wavs:
                    raise FileNotFoundError(
                        f"MLAAD audio directory has WAV files but no meta.csv: {audio_dir}"
                    )
                continue
            all_systems.add(system_dir)
            parsed = self._read_metadata_file(metadata_path, language_dir, system_dir)
            records.extend(parsed)
            referenced_by_dir[audio_dir].update(
                PurePosixPath(row["audio_relative"]).name for row in parsed
            )
        if not records:
            raise ValueError(f"No MLAAD metadata rows found under {fake_dir}")

        all_ids = [str(row["id"]) for row in records]
        duplicate_ids = [
            identifier for identifier, count in Counter(all_ids).items() if count > 1
        ]
        if duplicate_ids:
            raise ValueError(f"Duplicate MLAAD segment IDs: {duplicate_ids[:10]}")

        unreferenced_by_dir: Dict[str, List[str]] = {}
        for audio_dir, referenced in referenced_by_dir.items():
            actual = {
                path.name
                for path in audio_dir.iterdir()
                if path.is_file() and path.suffix.lower() == ".wav"
            }
            extras = sorted(actual - referenced)
            if extras:
                unreferenced_by_dir[audio_dir.relative_to(fake_dir).as_posix()] = extras
        extra_count = sum(map(len, unreferenced_by_dir.values()))
        if extra_count:
            examples = [
                f"{directory}/{name}"
                for directory, names in sorted(unreferenced_by_dir.items())
                for name in names[:3]
            ][:10]
            logging.warning(
                "Found %d MLAAD WAV files without metadata; they will be ignored. "
                "Examples: %s",
                extra_count,
                examples,
            )

        languages = sorted({str(row["language"]) for row in records})
        self._available_languages = tuple(languages)
        self._available_systems = tuple(sorted(all_systems))
        return records, set(all_systems)

    def _select_records(
        self, records: List[Dict[str, object]], available_systems: set[str]
    ) -> pd.DataFrame:
        """Filter records and assign a stable source-utterance subset."""
        if self.languages is not None:
            unknown = sorted(set(self.languages) - set(self._available_languages))
            if unknown:
                raise ValueError(
                    f"Unknown MLAAD languages {unknown}; available ISO 639-3 codes: "
                    f"{list(self._available_languages)}"
                )
        if self.systems is not None:
            unknown = sorted(set(self.systems) - available_systems)
            if unknown:
                raise ValueError(
                    f"Unknown MLAAD systems {unknown}; available model directories: "
                    f"{list(self._available_systems)}"
                )

        frame = pd.DataFrame(records)
        if self.split_strategy == "none":
            frame["subset"] = "unsplit"
        else:
            frame["subset"] = frame["source_utterance_id"].map(
                lambda source_id: self._split_for_source(
                    str(source_id),
                    self.split_seed,
                    self.train_fraction,
                    self.dev_fraction,
                )
            )

        if self.languages is not None:
            frame = frame.loc[frame["language"].isin(self.languages)]
        if self.systems is not None:
            frame = frame.loc[frame["system_dir"].isin(self.systems)]
        if self.components:
            frame = frame.loc[frame["component"].isin(self.components)]
        if self.subset != "all":
            frame = frame.loc[frame["subset"] == self.subset]

        missing: Counter[Tuple[str, str]] = Counter()
        existing = []
        corpus_root = self.corpus_dir.resolve()
        for row in frame.to_dict("records"):
            audio_path = self.corpus_dir / Path(str(row["audio_relative"]))
            resolved_path = audio_path.resolve()
            try:
                resolved_path.relative_to(corpus_root)
            except ValueError as exc:
                raise ValueError(
                    f"MLAAD audio path resolves outside corpus root: {audio_path}"
                ) from exc
            if not resolved_path.is_file():
                missing[(str(row["language"]), str(row["system_dir"]))] += 1
                continue
            row["storage_path"] = str(resolved_path)
            existing.append(row)

        for (language, system), count in sorted(missing.items()):
            logging.warning(
                "Skipping %d missing MLAAD audio files for language=%s system=%s",
                count,
                language,
                system,
            )
        if not existing:
            raise ValueError("No usable MLAAD recordings remain after selection")
        return (
            pd.DataFrame(existing)
            .sort_values("id", kind="stable")
            .reset_index(drop=True)
        )

    @staticmethod
    def _class_info(values: Sequence[object]) -> Optional[ClassInfo]:
        """Build a deterministic vocabulary for a nonempty segment column."""
        labels = sorted(
            {str(value) for value in values if not pd.isna(value) and str(value)}
        )
        if not labels:
            return None
        return ClassInfo(pd.DataFrame({"id": labels}))

    def _inspect_recordings(self, recordings: RecordingSet) -> None:
        """Read native rates and durations with the shared threaded helper."""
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
            raise RuntimeError(
                f"Audio inspection did not return recordings: {missing[:10]}"
            )
        recordings["sample_freq"] = [inspected[key][0] for key in recordings.index]
        recordings["duration"] = [inspected[key][1] for key in recordings.index]

    def _prepare(self) -> None:
        """Create and save MLAAD recording, segment, and class tables."""
        metadata, available_systems = self._discover_metadata()
        selected = self._select_records(metadata, available_systems)
        if self.use_kaldi_ids and selected["speaker"].isna().any():
            count = int(selected["speaker"].isna().sum())
            raise ValueError(
                "--use-kaldi-ids requires a known speaker for every selected MLAAD "
                f"recording; {count} selected recordings have unknown speakers"
            )
        if self.use_kaldi_ids:
            selected["id"] = selected.apply(
                lambda row: f"{row['speaker']}-{row['id']}", axis=1
            )

        recordings = RecordingSet(
            selected[["id", "storage_path"]].drop_duplicates("id").copy()
        )
        try:
            self._inspect_recordings(recordings)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to inspect MLAAD audio recordings: {exc}"
            ) from exc
        if (
            recordings["duration"].isna().any()
            or recordings["sample_freq"].isna().any()
        ):
            failed = recordings.index[
                recordings["duration"].isna() | recordings["sample_freq"].isna()
            ].tolist()
            raise RuntimeError(f"Failed to inspect MLAAD recordings: {failed[:10]}")
        recordings.sort()
        if self.target_sample_freq is not None:
            recordings["target_sample_freq"] = self.target_sample_freq

        selected = selected.set_index("id").loc[recordings.index].reset_index()
        recording_frame = recordings.df
        selected["duration"] = recording_frame["duration"].to_numpy(dtype=float)
        selected["original_bandwidth"] = (
            recording_frame["sample_freq"].astype(float).to_numpy() / 2
        )
        tts_mask = selected["component"].eq("tts")
        selected["spoof_det"] = np.where(tts_mask, "spoof", "bonafide")
        selected["original_spoof_det"] = "spoof"
        selected["spoof_method"] = pd.Series(
            np.where(tts_mask, "TTS", None), dtype="string"
        )
        selected["spoof_access"] = pd.Series(
            np.where(tts_mask, "LA", None), dtype="string"
        )
        selected["spoof_system"] = selected["system_dir"].map(
            lambda system: "mlaad-" + self._encode_id_part(str(system))
        )
        selected["vocoder"] = np.where(
            selected["component"].eq("griffin_lim"),
            "Griffin-Lim",
            None,
        )
        selected["vocoder_resynth"] = np.where(tts_mask, "N", "Y")
        selected["deepfake_model"] = selected["model_name"].where(tts_mask)
        selected["dataset"] = self.dataset_name()
        selected["corpusid"] = self.dataset_name()
        selected["tts_vc_target_speaker"] = selected["speaker"].where(tts_mask)
        selected.loc[tts_mask, "speaker"] = pd.NA

        segment_columns = [
            "id",
            "duration",
            "dataset",
            "corpusid",
            "subset",
            "language",
            "transcript",
            "speaker",
            "tts_vc_target_speaker",
            "gender",
            "component",
            "spoof_det",
            "original_spoof_det",
            "spoof_method",
            "spoof_access",
            "spoof_system",
            "acoustic_system",
            "vocoder",
            "vocoder_resynth",
            "deepfake_model",
            "training_data",
            "source_utterance_id",
            "is_original_language",
            "original_bandwidth",
        ]
        segments = SegmentSet(selected[segment_columns].copy())
        segments.sort()

        classes: Dict[str, ClassInfo] = {}
        for column in (
            "spoof_det",
            "original_spoof_det",
            "language",
            "speaker",
            "gender",
            "component",
            "spoof_method",
            "spoof_access",
            "spoof_system",
            "acoustic_system",
            "vocoder",
            "vocoder_resynth",
        ):
            class_info = self._class_info(segments[column].tolist())
            if class_info is not None:
                classes[column] = class_info

        classes.update(
            add_component_usage(
                segments,
                neural_codec_default=pd.Series("N", index=segments.index).where(
                    segments["component"].eq("griffin_lim")
                ),
            )
        )
        dataset = HyperDataset(
            segments,
            classes=classes,
            recordings=recordings,
            sparse_trials=False,
        )
        dataset.save(self.output_dir)
        logging.info(
            "Prepared %d MLAAD segments from %d recordings; components=%s labels=%s subsets=%s",
            len(segments),
            len(recordings),
            segments.df["component"].value_counts().to_dict(),
            segments.df["spoof_det"].value_counts().to_dict(),
            segments.df["subset"].value_counts().to_dict(),
        )
