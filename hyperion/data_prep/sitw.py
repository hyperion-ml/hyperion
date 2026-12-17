"""Prepare the official Speakers in the Wild speaker-recognition protocols."""

import logging
from concurrent.futures import ThreadPoolExecutor
from itertools import zip_longest
from pathlib import Path
from typing import Iterator, Optional

import numpy as np
import pandas as pd
import soundfile as sf
from jsonargparse import ArgumentParser

from ..utils import (
    ClassInfo,
    EnrollmentMap,
    HyperDataset,
    RecordingSet,
    SegmentSet,
    TrialKey,
)
from ..utils.misc import PathLike
from .data_prep import DataPrep

_PARTITIONS = ("enroll-core", "enroll-assist", "test-core", "test-multi")


class SITWDataPrep(DataPrep):
    """Build a SITW bundle for a whole subset or one protocol partition.

    Attributes:
        corpus_dir (Path): Root of the extracted SITW release.
        output_dir (Path): Destination for the HyperDataset bundle.
        subset (str): Official SITW development or evaluation split.
        use_kaldi_ids (bool): Whether to prefix audio IDs with the released POI ID.
        target_sample_freq (Optional[int]): Optional downstream resampling rate.
        num_threads (int): Workers used to inspect FLAC headers.
        partition (Optional[str]): Selected protocol partition, or None for the full subset.
    """

    def __init__(
        self,
        corpus_dir: PathLike,
        subset: str,
        output_dir: PathLike,
        use_kaldi_ids: bool = False,
        target_sample_freq: Optional[int] = None,
        num_threads: int = 10,
        partition: Optional[str] = None,
    ) -> None:
        if subset not in ("dev", "eval"):
            raise ValueError(f"SITW subset must be dev or eval, got {subset!r}")
        if num_threads < 1:
            raise ValueError("num_threads must be at least 1")
        if partition is not None and partition not in _PARTITIONS:
            raise ValueError(
                f"SITW partition must be one of {_PARTITIONS}, got {partition!r}"
            )
        super().__init__(
            corpus_dir, output_dir, use_kaldi_ids, target_sample_freq, num_threads
        )
        self.subset = subset
        self.partition = partition

    @staticmethod
    def dataset_name() -> str:
        """Return the registered CLI name."""
        return "sitw"

    @staticmethod
    def add_class_args(parser: ArgumentParser) -> None:
        """Add SITW subset selection and common preparation arguments.

        Args:
            parser: Parser to extend.
        """
        DataPrep.add_class_args(parser)
        parser.add_argument(
            "--subset",
            required=True,
            choices=("dev", "eval"),
            help="Official SITW development or evaluation subset.",
        )
        parser.add_argument(
            "--partition",
            choices=_PARTITIONS,
            default=None,
            help="Prepare one enrollment or test partition. Default: full subset.",
        )

    @staticmethod
    def _read_list(path: Path, columns: int) -> Iterator[tuple[str, ...]]:
        """Read a fixed-width whitespace-separated release list.

        Args:
            path: List or key file to read.
            columns: Expected number of fields in nonempty lines.

        Returns:
            Iterator of rows with IDs preserved as strings.
        """
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                fields = tuple(line.split())
                if fields:
                    if len(fields) != columns:
                        raise ValueError(
                            f"Expected {columns} fields in {path}:{line_number}"
                        )
                    yield fields

    @staticmethod
    def _read_metadata(path: Path) -> pd.DataFrame:
        """Read the released metadata indexed by its relative FLAC paths.

        Args:
            path: Released keys/meta.lst file.

        Returns:
            Recording metadata, including the person of interest (POI).
        """
        rows = []
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                fields = line.rstrip("\r\n").split(maxsplit=11)
                if fields:
                    if len(fields) < 11:
                        raise ValueError(
                            f"Incomplete SITW metadata in {path}:{line_number}"
                        )
                    rows.append(fields if len(fields) == 12 else [*fields, None])
        metadata = pd.DataFrame(
            rows,
            columns=[
                "release_path",
                "poi",
                "poi_gender",
                "mic_type",
                "session_id",
                "session_start",
                "session_end",
                "speaker_count",
                "session_artifacts",
                "session_degradation",
                "environment",
                "session_notes",
            ],
        ).set_index("release_path")
        if not metadata.index.is_unique:
            raise ValueError(f"Duplicate recording paths in {path}")
        metadata["poi"] = "sitw-" + metadata["poi"]
        metadata["poi_gender"] = metadata["poi_gender"].str.lower()
        for column in ("session_start", "session_end", "session_degradation"):
            metadata[column] = pd.to_numeric(metadata[column])
        return metadata

    @staticmethod
    def _flac_info(path: Path) -> tuple[float, int]:
        """Read the duration and sample rate of one released FLAC.

        Args:
            path: FLAC file referenced by the SITW protocol.

        Returns:
            Duration in seconds and native sample rate.
        """
        try:
            info = sf.info(path)
        except (OSError, RuntimeError) as error:
            if not path.exists():
                raise FileNotFoundError(
                    f"Missing SITW protocol audio: {path}"
                ) from error
            raise ValueError(f"Cannot read SITW protocol audio: {path}") from error
        if info.frames <= 0 or info.samplerate <= 0:
            raise ValueError(f"Empty or invalid SITW protocol audio: {path}")
        return info.frames / info.samplerate, info.samplerate

    def _make_audio(
        self,
        root: Path,
        enrollment_rows: dict[str, pd.DataFrame],
        test_paths: set[str],
    ) -> tuple[SegmentSet, RecordingSet, dict[str, str]]:
        """Build one recording per FLAC and virtual segments for Assist windows.

        Args:
            root: Release directory for the selected subset.
            enrollment_rows: Enrollment lists used to identify speakers and models.
            test_paths: Audio paths for the selected test conditions.

        Returns:
            Segment and recording tables and released full-clip path mapping.
        """
        core_rows = enrollment_rows.get("core")
        core_paths = set() if core_rows is None else set(core_rows["release_path"])
        enroll_core = core_rows if self.partition in (None, "enroll-core") else None
        enroll_assist = (
            enrollment_rows.get("assist")
            if self.partition in (None, "enroll-assist")
            else None
        )
        full_paths = set(test_paths)
        if enroll_core is not None:
            full_paths.update(core_paths)
        paths = set(full_paths)
        if enroll_assist is not None:
            paths.update(enroll_assist["release_path"])
        metadata = self._read_metadata(root / "keys/meta.lst")
        missing = paths.difference(metadata.index)
        if missing:
            raise ValueError(f"SITW paths missing from meta.lst: {sorted(missing)[:5]}")
        audio = metadata.loc[sorted(paths)].copy()
        local_paths = []
        for name in audio.index:
            relative = Path(name)
            if (
                len(relative.parts) != 2
                or relative.parts[0] != "audio"
                or relative.suffix != ".flac"
            ):
                raise ValueError(f"Unexpected SITW protocol audio path: {name}")
            local_paths.append(root / relative)
        audio["recording"] = [path.stem for path in local_paths]
        if self.use_kaldi_ids:
            audio["recording"] = audio["poi"] + "-" + audio["recording"]
        if not audio["recording"].is_unique:
            raise ValueError("Nonunique SITW recording IDs")

        with ThreadPoolExecutor(max_workers=self.num_threads) as workers:
            audio["duration"], audio["sample_freq"] = zip(
                *workers.map(self._flac_info, local_paths)
            )
        recordings = RecordingSet(
            pd.DataFrame(
                {
                    "id": audio["recording"].values,
                    "storage_path": [str(path) for path in local_paths],
                    "duration": audio["duration"].values,
                    "sample_freq": audio["sample_freq"].values,
                }
            )
        )
        if self.target_sample_freq is not None:
            recordings["target_sample_freq"] = self.target_sample_freq

        full = audio.loc[sorted(full_paths)].copy()
        full["id"] = full["recording"]
        full["start"] = 0.0
        single_speaker = full["speaker_count"].eq("1") | full.index.isin(core_paths)
        full["speaker"] = full["poi"].where(single_speaker)
        full["gender"] = full["poi_gender"].where(single_speaker)

        full_ids = full["id"]
        if enroll_core is not None:
            enroll_core["segmentid"] = enroll_core["release_path"].map(full_ids)
        segments = full
        if enroll_assist is not None:
            assist = self._make_assist_segments(audio, enroll_assist)
            enroll_assist["segmentid"] = assist["id"]
            segments = pd.concat([full, assist], ignore_index=True)
        if not segments["id"].is_unique:
            raise ValueError("Nonunique SITW segment IDs")
        segments["original_bandwidth"] = segments.pop("sample_freq") / 2
        segments["subset"] = self.subset
        if self.partition is not None:
            segments["partition"] = self.partition
        segments["dataset"] = self.dataset_name()
        segments["corpusid"] = "sitw"
        segments["source_type"] = "afv"
        segments.sort_values("id", inplace=True)
        segments.insert(0, "id", segments.pop("id"))
        recordings.sort()
        return SegmentSet(segments), recordings, full_ids.to_dict()

    @staticmethod
    def _make_assist_segments(
        audio: pd.DataFrame, enroll_assist: pd.DataFrame
    ) -> pd.DataFrame:
        """Build virtual segments for the released Assist windows.

        Args:
            audio: Metadata indexed by release audio path.
            enroll_assist: Released Assist models, paths, and time windows.

        Returns:
            One segment per Assist enrollment row.
        """
        assist = audio.loc[enroll_assist["release_path"]].reset_index(drop=True)
        start = enroll_assist["start"].to_numpy(dtype=float)
        end = enroll_assist["end"].to_numpy(dtype=float)
        invalid = (
            ~np.isfinite(start)
            | ~np.isfinite(end)
            | (start < 0)
            | (end <= start)
            | (start >= assist["duration"])
            | (end > assist["duration"] + 1 / assist["sample_freq"])
        )
        if invalid.any():
            examples = enroll_assist.loc[
                invalid, ["modelid", "release_path", "start", "end"]
            ]
            raise ValueError(
                f"Invalid SITW Assist windows: {examples.head().to_dict('records')}"
            )
        assist["id"] = assist["recording"] + "-assist-" + enroll_assist["modelid"]
        assist["start"] = start
        assist["duration"] = np.minimum(end, assist["duration"]) - start
        assist["speaker"] = assist["poi"]
        assist["gender"] = assist["poi_gender"]

        return assist

    def _make_trial_key(
        self, root: Path, condition: str, model_ids: list[str], test_ids: dict[str, str]
    ) -> TrialKey:
        """Read an official key with its corresponding unlabeled trial list.

        Args:
            root: Release directory for the selected subset.
            condition: One of the four released enrollment/test conditions.
            model_ids: Released model IDs from the condition's enrollment map.
            test_ids: Release paths mapped to final test segment IDs.

        Returns:
            Label masks for precisely the listed trials.
        """
        trial_file = root / "lists" / f"trial-{condition}.lst"
        key_file = root / "keys" / f"{condition}.lst"
        model_index = {model: i for i, model in enumerate(model_ids)}
        test_index = {path: i for i, path in enumerate(test_ids)}
        shape = (len(model_ids), len(test_ids))
        target = np.zeros(shape, dtype=bool)
        nontarget = np.zeros(shape, dtype=bool)
        for pair, key in zip_longest(
            self._read_list(trial_file, 2), self._read_list(key_file, 3)
        ):
            if pair is None or key is None:
                raise ValueError(
                    f"Different trial counts in {trial_file} and {key_file}"
                )
            model, path, label = key
            if pair != (model, path):
                raise ValueError(
                    f"Mismatched SITW trial in {trial_file} and {key_file}: {pair!r} vs {key!r}"
                )
            if model not in model_index or path not in test_index:
                raise ValueError(
                    f"Unknown SITW model or test segment in {key_file}: {model} {path}"
                )
            i, j = model_index[model], test_index[path]
            if target[i, j] or nontarget[i, j]:
                raise ValueError(f"Duplicate SITW trial in {key_file}: {model} {path}")
            if label == "tgt":
                target[i, j] = True
            elif label == "imp":
                nontarget[i, j] = True
            else:
                raise ValueError(f"Unknown SITW label {label!r} in {key_file}")
        if not (target.any() or nontarget.any()):
            raise ValueError(f"No SITW trials in {key_file}")
        return TrialKey(model_ids, list(test_ids.values()), target, nontarget)

    def _prepare(self) -> None:
        """Save the selected SITW protocol audio and its enrollment maps or keys."""
        root = self.corpus_dir.absolute() / self.subset
        lists = root / "lists"
        logging.info(
            "Preparing SITW %s %s", self.subset, self.partition or "full subset"
        )
        enrollment_rows = {}
        for condition, extra_fields in (("core", []), ("assist", ["start", "end"])):
            if (
                self.partition in ("enroll-core", "enroll-assist")
                and self.partition != f"enroll-{condition}"
            ):
                continue
            columns = ["modelid", "release_path", *extra_fields]
            rows = list(
                self._read_list(lists / f"enroll-{condition}.lst", len(columns))
            )
            if not rows or len(set(rows)) != len(rows):
                raise ValueError(
                    f"Empty or duplicate SITW {condition} enrollment rows in {lists}"
                )
            enrollment_rows[condition] = pd.DataFrame(rows, columns=columns)
        test_paths = {}
        for condition in ("core", "multi"):
            if self.partition not in (None, f"test-{condition}"):
                continue
            paths = [
                row[0] for row in self._read_list(lists / f"test-{condition}.lst", 1)
            ]
            if not paths or len(set(paths)) != len(paths):
                raise ValueError(
                    f"Empty or duplicate SITW {condition} test paths in {lists}"
                )
            test_paths[condition] = paths

        segments, recordings, full_ids = self._make_audio(
            root,
            enrollment_rows,
            {path for paths in test_paths.values() for path in paths},
        )
        enrollments = {
            f"enroll_{condition}": EnrollmentMap(rows[["modelid", "segmentid"]].copy())
            for condition, rows in enrollment_rows.items()
            if self.partition in (None, f"enroll-{condition}")
        }
        trials = {}
        for enrollment, rows in enrollment_rows.items():
            for test_condition, paths in test_paths.items():
                condition = f"{enrollment}-{test_condition}"
                key = self._make_trial_key(
                    root,
                    condition,
                    sorted(rows["modelid"].unique()),
                    {path: full_ids[path] for path in paths},
                )
                trials[condition] = key
                logging.info(
                    "SITW %s %s: %d targets, %d nontargets",
                    self.subset,
                    condition,
                    key.tar.sum(),
                    key.non.sum(),
                )
        classes = {
            name: ClassInfo(
                pd.DataFrame({"id": sorted(segments.df[name].dropna().unique())})
            )
            for name in ("speaker", "gender")
            if segments.df[name].notna().any()
        }
        HyperDataset(
            segments=segments,
            recordings=recordings,
            classes=classes,
            enrollments=enrollments,
            trials=trials,
        ).save(self.output_dir)
