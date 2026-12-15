"""Data preparation for the In-The-Wild deepfake detection corpus."""

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import quote

import numpy as np
import pandas as pd
from jsonargparse import ArgumentParser

from ..utils import ClassInfo, HyperDataset, RecordingSet, SegmentSet, TrialKey
from ..utils.misc import PathLike
from .data_prep import DataPrep
from .spoof_components import add_component_usage


class InTheWildDataPrep(DataPrep):
    """Prepare the In-The-Wild evaluation corpus.

    The corpus is a flat collection of WAV files described by ``meta.csv``.
    Audio is referenced in place, with native sample rates and durations
    measured during preparation.

    Attributes:
        corpus_dir (Path): Root containing ``meta.csv`` and WAV files.
        output_dir (Path): Destination for the prepared HyperDataset.
        subset (str): The supported ``eval`` selection.
        use_kaldi_ids (bool): Whether to prefix segment IDs with speaker IDs.
        target_sample_freq (Optional[int]): Optional downstream sample rate.
        num_threads (int): Number of audio inspection workers.
    """

    _SUBSETS = ("eval",)
    _LABELS = {"bona-fide": "bonafide", "bonafide": "bonafide", "spoof": "spoof"}
    _METADATA_FILE = "meta.csv"
    # Exact-name matches against the released VoxCeleb1/2 speaker metadata.
    # Unlisted names retain their In-The-Wild-scoped identities.
    _VOXCELEB_SPEAKERS = {
        "Adam Driver": "id10012",
        "Jeff Goldblum": "id10463",
        "John Cleese": "id10524",
        "Louis C.K.": "id10710",
        "Dave Chappelle": "id02005",
        "Gilbert Gottfried": "id03087",
        "Kamala Harris": "id04538",
        "Nick Offerman": "id06484",
        "Tucker Carlson": "id08714",
    }

    def __init__(
        self,
        corpus_dir: PathLike,
        output_dir: PathLike,
        subset: str = "eval",
        use_kaldi_ids: bool = False,
        target_sample_freq: Optional[int] = None,
        num_threads: int = 10,
    ) -> None:
        """Initialize In-The-Wild preparation.

        Args:
            corpus_dir: Corpus root containing metadata and audio.
            output_dir: Destination for Hyperion tables.
            subset: Must be ``eval``; this corpus has no official train/dev split.
            use_kaldi_ids: Prefix segment IDs with speaker IDs.
            target_sample_freq: Optional downstream resampling target.
            num_threads: Number of concurrent audio-inspection workers.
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
        return "in_the_wild"

    @staticmethod
    def add_class_args(parser: ArgumentParser) -> None:
        """Add common and In-The-Wild CLI arguments.

        Args:
            parser: Argument parser to extend.
        """
        DataPrep.add_class_args(parser)
        parser.add_argument(
            "--subset",
            choices=InTheWildDataPrep._SUBSETS,
            default="eval",
            help="Prepare the official evaluation set.",
        )

    @staticmethod
    def _encode(value: str) -> str:
        """Percent-encode values so IDs remain unambiguous and stable."""
        return quote(value, safe="-_.")

    def _read_metadata(self) -> pd.DataFrame:
        """Read and validate the CSV, excluding missing files before audio IO.

        Returns:
            Valid metadata rows with normalized labels and resolved audio paths.
        """
        metadata_path = self.corpus_dir / self._METADATA_FILE
        if not self.corpus_dir.is_dir():
            raise FileNotFoundError(f"Corpus directory not found: {self.corpus_dir}")
        if not metadata_path.is_file():
            raise FileNotFoundError(f"In-The-Wild metadata not found: {metadata_path}")
        try:
            frame = pd.read_csv(metadata_path, encoding="utf-8-sig", dtype=str)
        except Exception as exc:
            raise ValueError(
                f"Could not read In-The-Wild metadata {metadata_path}"
            ) from exc
        frame.columns = [str(column).strip() for column in frame.columns]
        required = {"file", "speaker", "label"}
        missing_columns = required - set(frame.columns)
        if missing_columns:
            raise ValueError(
                f"{metadata_path} is missing required columns: {sorted(missing_columns)}"
            )
        frame = frame[["file", "speaker", "label"]].copy()
        for column in frame.columns:
            frame[column] = frame[column].fillna("").str.strip()
        if (frame["file"] == "").any() or (frame["speaker"] == "").any():
            raise ValueError(f"{metadata_path} contains an empty file or speaker value")

        unsafe = frame["file"].map(
            lambda value: Path(value).name != value
            or Path(value).is_absolute()
            or "\\" in value
            or Path(value).suffix.lower() != ".wav"
        )
        if unsafe.any():
            values = frame.loc[unsafe, "file"].head(5).tolist()
            raise ValueError(f"Metadata file names must be flat WAV names: {values}")
        duplicate_files = frame.loc[frame["file"].duplicated(keep=False), "file"]
        if not duplicate_files.empty:
            raise ValueError(
                f"Duplicate file entries in {metadata_path}: "
                f"{duplicate_files.drop_duplicates().head(5).tolist()}"
            )

        normalized_labels = frame["label"].str.lower()
        invalid = ~normalized_labels.isin(self._LABELS)
        if invalid.any():
            values = frame.loc[invalid, "label"].drop_duplicates().head(5).tolist()
            raise ValueError(
                f"Unsupported In-The-Wild labels in {metadata_path}: {values}"
            )
        frame["original_label"] = frame["label"]
        frame["spoof_det"] = normalized_labels.map(self._LABELS)

        paths = frame["file"].map(lambda name: self.corpus_dir / name)
        exists = paths.map(Path.is_file)
        missing = frame.loc[~exists, "file"].tolist()
        if missing:
            logging.warning(
                "Skipping %d In-The-Wild metadata rows with missing audio files; examples: %s",
                len(missing),
                missing[:5],
            )
        frame = frame.loc[exists].copy()
        frame["storage_path"] = paths.loc[exists].map(lambda path: str(path.resolve()))

        metadata_names = set(frame["file"])
        disk_names = {
            path.name
            for path in self.corpus_dir.iterdir()
            if path.is_file() and path.suffix.lower() == ".wav"
        }
        unlisted = sorted(disk_names - metadata_names)
        if unlisted:
            logging.warning(
                "Ignoring %d unlisted In-The-Wild WAV files; examples: %s",
                len(unlisted),
                unlisted[:5],
            )

        frame["speaker_name"] = frame["speaker"]
        frame["in_the_wild_speaker"] = frame["speaker_name"].map(
            lambda name: f"in_the_wild-{self._encode(name)}"
        )
        frame["in_the_wild_speaker_name"] = frame["speaker_name"]
        frame["speaker"] = frame["speaker_name"].map(self._VOXCELEB_SPEAKERS)
        frame["speaker"] = frame["speaker"].fillna(frame["in_the_wild_speaker"])
        frame["id"] = frame["file"].map(
            lambda name: f"in_the_wild-{self._encode(Path(name).stem)}"
        )
        if self.use_kaldi_ids:
            frame["id"] = frame["in_the_wild_speaker"] + "-" + frame["id"]
        duplicate_ids = frame.loc[frame["id"].duplicated(keep=False), "id"]
        if not duplicate_ids.empty:
            raise ValueError(
                "Duplicate generated In-The-Wild IDs: "
                f"{duplicate_ids.drop_duplicates().head(5).tolist()}"
            )
        if frame.empty:
            raise ValueError("No In-The-Wild metadata rows reference existing audio")
        for label in ("bonafide", "spoof"):
            if not frame["spoof_det"].eq(label).any():
                raise ValueError(
                    f"In-The-Wild eval set has no usable {label} recordings"
                )
        return frame.sort_values("id", kind="stable").reset_index(drop=True)

    def _inspect_recordings(self, recordings: RecordingSet) -> None:
        """Inspect native sample rates and durations using shared audio readers.

        Args:
            recordings: Recording manifest to inspect and update.
        """
        ids = recordings.index.to_numpy()
        chunks = [
            chunk
            for chunk in np.array_split(ids, min(self.num_threads, len(ids)))
            if len(chunk)
        ]
        futures = []
        try:
            with ThreadPoolExecutor(max_workers=len(chunks)) as pool:
                for chunk in chunks:
                    part = RecordingSet(recordings.df.loc[chunk].reset_index(drop=True))
                    futures.append(pool.submit(RecordingSet._get_durations, part, 1, 1))
                results = [future.result() for future in as_completed(futures)]
        except Exception as exc:
            for recording_id, path in recordings["storage_path"].items():
                one = RecordingSet(
                    recordings.df.loc[[recording_id]].reset_index(drop=True)
                )
                try:
                    RecordingSet._get_durations(one, 1, 1)
                except Exception as file_exc:
                    raise RuntimeError(
                        f"Could not inspect In-The-Wild audio file: {path}"
                    ) from file_exc
            raise RuntimeError("Failed to inspect In-The-Wild recordings") from exc

        inspected = {
            recording_id: (sample_freq, duration)
            for ids_chunk, sample_freqs, durations in results
            for recording_id, sample_freq, duration in zip(
                ids_chunk, sample_freqs, durations
            )
        }
        recordings["sample_freq"] = [inspected[key][0] for key in recordings.index]
        recordings["duration"] = [inspected[key][1] for key in recordings.index]

    @staticmethod
    def _class_info(values: pd.Series, fixed: Optional[List[str]] = None) -> ClassInfo:
        """Create deterministic class metadata, omitting missing values."""
        labels = fixed or sorted(values.dropna().astype(str).unique())
        return ClassInfo(pd.DataFrame({"id": labels}))

    @staticmethod
    def _make_key(frame: pd.DataFrame) -> TrialKey:
        """Create a bonafide-versus-spoof key over all selected segments."""
        ordered = frame.sort_index(kind="stable")
        targets = ordered["spoof_det"].eq("bonafide").to_numpy()[None, :]
        return TrialKey(["bonafide"], ordered.index.to_numpy(), targets, ~targets)

    def _prepare(self) -> None:
        """Build and save In-The-Wild recording, segment, class, and trial tables."""
        metadata = self._read_metadata()
        recordings = RecordingSet(metadata[["id", "storage_path"]].copy())
        self._inspect_recordings(recordings)
        recordings.sort()
        if self.target_sample_freq is not None:
            recordings["target_sample_freq"] = self.target_sample_freq

        ordered = metadata.set_index("id").loc[recordings.index].reset_index()
        ordered["duration"] = recordings["duration"].to_numpy()
        ordered["original_bandwidth"] = (
            recordings["sample_freq"].astype(float).to_numpy() / 2
        )
        is_spoof = ordered["spoof_det"].eq("spoof")
        ordered["subset"] = "eval"
        ordered["dataset"] = self.dataset_name()
        ordered["corpusid"] = self.dataset_name()
        ordered["spoof_system"] = pd.NA
        ordered.loc[is_spoof, "spoof_system"] = "in_the_wild-unknown"
        ordered["spoof_method"] = pd.NA
        ordered["spoof_access"] = pd.NA
        ordered.loc[is_spoof, "spoof_access"] = "LA"
        ordered["acoustic_system"] = pd.NA
        ordered["vocoder"] = pd.NA
        ordered["language"] = "eng"
        ordered["source_type"] = pd.NA
        ordered["neural_codec_resynth"] = "N"
        ordered["neural_codec_type"] = pd.NA
        ordered["tts_vc_target_speaker"] = ordered["speaker"].where(is_spoof)
        ordered.loc[is_spoof, "speaker"] = pd.NA

        segment_columns = [
            "id",
            "speaker",
            "tts_vc_target_speaker",
            "in_the_wild_speaker",
            "in_the_wild_speaker_name",
            "duration",
            "subset",
            "dataset",
            "corpusid",
            "spoof_det",
            "spoof_system",
            "spoof_method",
            "spoof_access",
            "acoustic_system",
            "vocoder",
            "language",
            "source_type",
            "original_bandwidth",
            "neural_codec_resynth",
            "neural_codec_type",
            "original_label",
        ]
        segments = SegmentSet(ordered[segment_columns].copy())
        segments.sort()
        classes: Dict[str, ClassInfo] = {
            "speaker": ClassInfo(
                pd.DataFrame(
                    {
                        "id": sorted(ordered["speaker"].dropna().unique()),
                        "name": [
                            ordered.loc[
                                ordered.speaker.eq(speaker), "speaker_name"
                            ].iloc[0]
                            for speaker in sorted(ordered["speaker"].dropna().unique())
                        ],
                    }
                )
            ),
            "spoof_det": self._class_info(segments["spoof_det"], ["bonafide", "spoof"]),
        }
        for column in (
            "spoof_system",
            "spoof_method",
            "spoof_access",
            "acoustic_system",
            "vocoder",
            "language",
            "neural_codec_resynth",
        ):
            values = segments[column]
            if values.notna().any():
                classes[column] = self._class_info(values)

        trials = {"trials_spoof_det_eval": self._make_key(segments.df)}
        classes.update(add_component_usage(segments))
        HyperDataset(
            segments=segments,
            recordings=recordings,
            classes=classes,
            trials=trials,
            sparse_trials=False,
        ).save(self.output_dir)
        logging.info(
            "Prepared %d In-The-Wild files (%s); %d speakers, duration %.2f hours",
            len(segments),
            segments.df.spoof_det.value_counts().to_dict(),
            segments.df.speaker.nunique(),
            segments.df.duration.sum() / 3600,
        )
