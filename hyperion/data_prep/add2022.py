"""Data preparation for the ADD 2022 fake speech detection corpus."""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from jsonargparse import ArgumentParser

from ..utils import ClassInfo, HyperDataset, RecordingSet, SegmentSet, TrialKey
from ..utils.misc import PathLike
from .data_prep import DataPrep
from .spoof_components import add_component_usage


class ADD2022DataPrep(DataPrep):
    """Prepare ADD 2022 train, dev, and evaluation protocols.

    Released labels are retained in ``original_spoof_det``. Entries labeled
    fake remain spoof unless their pure reconstruction provenance is confirmed.
    Track 3 round 1 and round 2 are kept separate because their filenames
    overlap while referring to different recordings.

    Attributes:
        corpus_dir (Path): ADD 2022 root directory.
        output_dir (Path): Destination HyperDataset directory.
        subset (str): Requested partition or partition combination.
        use_kaldi_ids (bool): Accepted for API consistency; no speaker IDs are
            available to use as a prefix.
        target_sample_freq (Optional[int]): Optional downstream sample rate.
        num_threads (int): Number of workers used for audio inspection.
    """

    _PARTITIONS = {
        "train": ("ADD_train_dev/train", "ADD_train_dev/label/train_label.txt"),
        "dev": ("ADD_train_dev/dev", "ADD_train_dev/label/dev_label.txt"),
        "eval_t1": ("track1_test/track1test", "track1_test/track1_label.txt"),
        "eval_t3r1": (
            "track3_test/R1/track3test_data/track3test",
            "track3_test/R1/track3_R1_label.txt",
        ),
        "eval_t3r2": (
            "track3_test/R2/track32test_data/track32test",
            "track3_test/R2/track3_R2_label.txt",
        ),
    }
    _SUBSETS = (
        "train",
        "dev",
        "eval_t1",
        "eval_t3r1",
        "eval_t3r2",
        "eval_arena",
        "eval",
        "all",
    )
    _SUBSET_PARTITIONS = {
        "train": ("train",),
        "dev": ("dev",),
        "eval_t1": ("eval_t1",),
        "eval_t3r1": ("eval_t3r1",),
        "eval_t3r2": ("eval_t3r2",),
        "eval_arena": ("eval_t1", "eval_t3r2"),
        "eval": ("eval_t1", "eval_t3r1", "eval_t3r2"),
        "all": ("train", "dev", "eval_t1", "eval_t3r1", "eval_t3r2"),
    }

    def __init__(
        self,
        corpus_dir: PathLike,
        output_dir: PathLike,
        subset: str = "all",
        use_kaldi_ids: bool = False,
        target_sample_freq: Optional[int] = None,
        num_threads: int = 10,
    ) -> None:
        """Initialize ADD 2022 preparation.

        Args:
            corpus_dir: Root of the extracted ADD 2022 corpus.
            output_dir: Destination for Hyperion manifests.
            subset: One supported partition or combination.
            use_kaldi_ids: Accepted for consistency; speaker IDs are absent.
            target_sample_freq: Optional target rate for downstream readers.
            num_threads: Number of audio inspection workers.
        """
        if subset not in self._SUBSETS:
            raise ValueError(f"subset must be one of {self._SUBSETS}, got {subset!r}")
        if num_threads < 1:
            raise ValueError("num_threads must be at least 1")
        super().__init__(
            corpus_dir,
            output_dir,
            use_kaldi_ids,
            target_sample_freq,
            num_threads,
        )
        self.subset = subset

    @staticmethod
    def dataset_name() -> str:
        """Return the registered CLI dataset name."""
        return "add2022"

    @staticmethod
    def add_class_args(parser: ArgumentParser) -> None:
        """Add common and ADD 2022 arguments.

        Args:
            parser: Parser to extend.
        """
        DataPrep.add_class_args(parser)
        parser.add_argument(
            "--subset",
            choices=ADD2022DataPrep._SUBSETS,
            default="all",
            help="Select one condition, the Arena conditions, eval, or all data.",
        )

    @classmethod
    def _read_partition(cls, corpus_dir: Path, condition: str) -> pd.DataFrame:
        """Read and validate one official ADD 2022 protocol.

        Args:
            corpus_dir: Corpus root.
            condition: Partition name from ``_PARTITIONS``.

        Returns:
            Protocol rows with normalized original labels and source filenames.
        """
        audio_rel, protocol_rel = cls._PARTITIONS[condition]
        audio_dir = corpus_dir / audio_rel
        protocol_path = corpus_dir / protocol_rel
        if not audio_dir.is_dir():
            raise FileNotFoundError(f"ADD 2022 audio directory not found: {audio_dir}")
        if not protocol_path.is_file():
            raise FileNotFoundError(f"ADD 2022 protocol not found: {protocol_path}")

        rows: List[Dict[str, object]] = []
        seen = set()
        field_count = 3 if condition == "eval_t3r2" else 2
        for line_number, line in enumerate(
            protocol_path.read_text(encoding="utf-8-sig").splitlines(), 1
        ):
            fields = line.split()
            if not fields:
                continue
            if len(fields) != field_count:
                raise ValueError(
                    f"{protocol_path}:{line_number}: expected {field_count} fields, "
                    f"got {len(fields)}"
                )
            filename, label = fields[:2]
            path = Path(filename)
            if (
                path.is_absolute()
                or path.name != filename
                or "\\" in filename
                or path.suffix.lower() != ".wav"
            ):
                raise ValueError(
                    f"{protocol_path}:{line_number}: unsafe audio filename {filename!r}"
                )
            if filename in seen:
                raise ValueError(
                    f"{protocol_path}:{line_number}: duplicate filename {filename!r}"
                )
            seen.add(filename)
            normalized = label.lower()
            if normalized not in ("genuine", "fake"):
                raise ValueError(
                    f"{protocol_path}:{line_number}: unsupported label {label!r}"
                )
            row: Dict[str, object] = {
                "filename": filename,
                "original_spoof_det": (
                    "bonafide" if normalized == "genuine" else "spoof"
                ),
                "condition": condition,
                "audio_dir": str(audio_dir),
            }
            if field_count == 3:
                row["protocol_group"] = fields[2]
            rows.append(row)

        if not rows:
            raise ValueError(f"ADD 2022 protocol is empty: {protocol_path}")
        frame = pd.DataFrame(rows)
        frame["storage_path"] = frame.apply(
            lambda row: str((Path(row.audio_dir) / row.filename).resolve()), axis=1
        )
        exists = frame.storage_path.map(lambda value: Path(value).is_file())
        missing = frame.loc[~exists, "filename"].tolist()
        if missing:
            logging.warning(
                "Skipping %d ADD 2022 %s entries with missing audio; examples: %s",
                len(missing),
                condition,
                missing[:5],
            )
        frame = frame.loc[exists].copy()
        if frame.empty:
            raise ValueError(f"ADD 2022 {condition} has no usable audio files")
        frame["subset"] = "eval" if condition.startswith("eval_") else condition
        frame["id"] = frame.apply(
            lambda row: f"add2022-{condition}-{Path(row.filename).stem}", axis=1
        )
        return frame.drop(columns="audio_dir").reset_index(drop=True)

    def _discover(self) -> pd.DataFrame:
        """Read the selected partitions and construct normalized metadata."""
        if not self.corpus_dir.is_dir():
            raise FileNotFoundError(
                f"ADD 2022 corpus directory not found: {self.corpus_dir}"
            )
        partitions = self._SUBSET_PARTITIONS[self.subset]
        frames = [self._read_partition(self.corpus_dir, name) for name in partitions]
        metadata = pd.concat(frames, ignore_index=True, sort=False)
        if metadata.id.duplicated().any():
            duplicates = metadata.loc[metadata.id.duplicated(keep=False), "id"].head(5)
            raise ValueError(f"Duplicate generated ADD 2022 IDs: {duplicates.tolist()}")

        metadata["spoof_det"] = metadata["original_spoof_det"]
        is_spoof = metadata.spoof_det.eq("spoof")
        for column in (
            "spoof_system",
            "spoof_method",
            "spoof_access",
            "acoustic_system",
            "vocoder",
            "source_type",
            "vocoder_resynth",
            "neural_codec_resynth",
            "neural_codec_type",
        ):
            metadata[column] = pd.NA
        metadata.loc[is_spoof, "spoof_system"] = "add2022-unknown"
        metadata.loc[~is_spoof, "vocoder_resynth"] = "N"
        metadata["neural_codec_resynth"] = "N"
        metadata["language"] = "cmn"
        metadata["dataset"] = self.dataset_name()
        metadata["corpusid"] = self.dataset_name()
        return metadata.sort_values(["condition", "id"], kind="stable").reset_index(
            drop=True
        )

    def _make_recordings(self, metadata: pd.DataFrame) -> RecordingSet:
        """Create and inspect recordings using the shared DataPrep reader.

        Args:
            metadata: Discovered protocol metadata.

        Returns:
            Sorted recording manifest with duration and native sample rate.
        """
        recordings = RecordingSet(metadata[["id", "storage_path"]].copy())
        recordings.sort()
        try:
            self.get_recording_duration(recordings)
        except Exception as exc:
            for recording_id, path in recordings["storage_path"].items():
                one = RecordingSet(
                    recordings.df.loc[[recording_id]].reset_index(drop=True)
                )
                try:
                    RecordingSet._get_durations(one, 1, 1)
                except Exception as file_exc:
                    raise RuntimeError(
                        f"Could not inspect ADD 2022 audio: {path}"
                    ) from file_exc
            raise RuntimeError("Failed to inspect ADD 2022 recordings") from exc
        if self.target_sample_freq is not None:
            recordings["target_sample_freq"] = self.target_sample_freq
        return recordings

    @staticmethod
    def _class_info(
        values: pd.Series, fixed: Optional[Tuple[str, ...]] = None
    ) -> ClassInfo:
        """Build deterministic class metadata without missing values."""
        ids = (
            list(fixed)
            if fixed is not None
            else sorted(values.dropna().astype(str).unique())
        )
        return ClassInfo(pd.DataFrame({"id": ids}))

    @staticmethod
    def _make_key(frame: pd.DataFrame, label_column: str) -> TrialKey:
        """Create a bonafide-target binary detection key."""
        ordered = frame.reset_index(drop=True).sort_values("id", kind="stable")
        targets = ordered[label_column].eq("bonafide").to_numpy()[None, :]
        return TrialKey(
            model_set=["bonafide"],
            seg_set=ordered.id.to_numpy(),
            tar=targets,
            non=~targets,
        )

    def _prepare(self) -> None:
        """Build and save ADD 2022 manifests and condition-specific trial keys."""
        metadata = self._discover()
        recordings = self._make_recordings(metadata)
        ordered = metadata.set_index("id").loc[recordings.index].reset_index()
        ordered["duration"] = recordings["duration"].to_numpy(dtype=float)
        ordered["original_bandwidth"] = (
            recordings["sample_freq"].to_numpy(dtype=float) / 2
        )
        segments = SegmentSet(ordered.drop(columns="storage_path"))
        segments.sort()

        class_columns = (
            "language",
            "condition",
            "spoof_det",
            "original_spoof_det",
            "spoof_system",
            "spoof_method",
            "acoustic_system",
            "vocoder",
            "vocoder_resynth",
            "neural_codec_resynth",
        )
        classes = {
            column: self._class_info(
                segments[column],
                (
                    ("bonafide", "spoof")
                    if column in ("spoof_det", "original_spoof_det")
                    else None
                ),
            )
            for column in class_columns
            if segments[column].notna().any()
        }
        trials = {}
        for condition in self._SUBSET_PARTITIONS[self.subset]:
            if condition == "train":
                continue
            part = segments.df.loc[segments.df.condition.eq(condition)]
            for label_column in ("spoof_det", "original_spoof_det"):
                trials[f"trials_{label_column}_{condition}"] = self._make_key(
                    part, label_column
                )
        classes.update(
            add_component_usage(
                segments, known_originals=segments["spoof_det"].eq("bonafide")
            )
        )
        HyperDataset(
            segments=segments,
            recordings=recordings,
            classes=classes,
            trials=trials,
            sparse_trials=False,
        ).save(self.output_dir)
        logging.info(
            "Prepared %d ADD 2022 recordings for subset=%s, counts=%s, rates=%s",
            len(segments),
            self.subset,
            segments.df.groupby(["condition", "spoof_det"]).size().to_dict(),
            sorted(recordings.df.sample_freq.unique().tolist()),
        )
