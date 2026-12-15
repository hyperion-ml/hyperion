"""Data preparation for the LibriSeVoc vocoder reconstruction corpus."""

import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from jsonargparse import ArgumentParser

from ..utils import ClassInfo, HyperDataset, RecordingSet, SegmentSet, TrialKey
from ..utils.misc import PathLike
from .data_prep import DataPrep
from .spoof_components import add_component_usage


class LibriSeVocDataPrep(DataPrep):
    """Prepare LibriSeVoc originals and neural-vocoder reconstructions.

    The released split lists assign source LibriTTS utterances to train, dev,
    and test. Each original and every available reconstruction receives the
    same split. Pure vocoder reconstruction is considered bona fide for spoof
    detection and is separately labeled by ``vocoder_resynth``.

    Attributes:
        corpus_dir (Path): Root containing the seven condition directories.
        output_dir (Path): Destination for the HyperDataset bundle.
        subset (str): Requested ``all``, ``train``, ``dev``, or ``eval`` split.
        protocol_dir (Path): Directory containing train/dev/test protocol lists.
        use_kaldi_ids (bool): Whether to prefix recording IDs with speaker IDs.
        target_sample_freq (Optional[int]): Optional downstream sample rate.
        num_threads (int): Number of concurrent audio inspection workers.
    """

    _SUBSETS = ("all", "train", "dev", "eval")
    _SPLIT_FILES = {"train": "train.txt", "dev": "dev.txt", "eval": "test.txt"}
    _CONDITIONS = (
        "gt",
        "wavenet",
        "wavernn",
        "wavegrad",
        "diffwave",
        "melgan",
        "parallel_wave_gan",
    )
    _VOCODERS = {
        "wavenet": "WaveNet",
        "wavernn": "WaveRNN",
        "wavegrad": "WaveGrad",
        "diffwave": "DiffWave",
        "melgan": "MelGAN",
        "parallel_wave_gan": "ParallelWaveGAN",
    }
    _ORIGINAL_FILE_RE = re.compile(r"(?P<id>\d+_\d+_\d+_\d+)\.wav\Z")
    _RECON_FILE_RE = re.compile(r"(?P<id>\d+_\d+_\d+_\d+)_gen\.wav\Z")

    def __init__(
        self,
        corpus_dir: PathLike,
        output_dir: PathLike,
        subset: str = "all",
        protocol_dir: Optional[PathLike] = None,
        use_kaldi_ids: bool = False,
        target_sample_freq: Optional[int] = None,
        num_threads: int = 10,
    ) -> None:
        """Initialize LibriSeVoc preparation.

        Args:
            corpus_dir: Corpus root containing condition directories.
            output_dir: Destination for the prepared dataset.
            subset: Split to prepare, or ``all`` for all three partitions.
            protocol_dir: Directory containing the released split lists.
                Defaults to ``corpus_dir``.
            use_kaldi_ids: Prefix recording IDs with their Libri speaker IDs.
            target_sample_freq: Optional downstream resampling target.
            num_threads: Number of concurrent audio inspection workers.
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
        self.protocol_dir = Path(protocol_dir) if protocol_dir else self.corpus_dir

    @staticmethod
    def dataset_name() -> str:
        """Return the registered CLI data-preparation name."""
        return "librisevoc"

    @staticmethod
    def add_class_args(parser: ArgumentParser) -> None:
        """Add common and LibriSeVoc command-line options.

        Args:
            parser: Argument parser to extend.
        """
        DataPrep.add_class_args(parser)
        parser.add_argument(
            "--subset",
            choices=LibriSeVocDataPrep._SUBSETS,
            default="all",
            help="Select a released split or combine train, dev, and eval.",
        )
        parser.add_argument(
            "--protocol-dir",
            type=Path,
            default=None,
            help="Directory containing train.txt, dev.txt, and test.txt; "
            "defaults to the corpus directory.",
        )

    @classmethod
    def _parse_source_id(cls, value: str, source: str) -> str:
        """Validate and return a four-part LibriTTS utterance ID."""
        candidate = Path(value)
        if candidate.name != value or candidate.is_absolute() or "\\" in value:
            raise ValueError(f"Unsafe LibriSeVoc {source} entry: {value!r}")
        match = cls._ORIGINAL_FILE_RE.fullmatch(value)
        if match is None:
            raise ValueError(f"Malformed LibriSeVoc {source} entry: {value!r}")
        return match.group("id")

    def _read_protocols(self) -> Dict[str, List[str]]:
        """Read all released lists and verify their IDs form disjoint splits.

        Returns:
            Source utterance IDs in their source-list order for each split.
        """
        protocols: Dict[str, List[str]] = {}
        source_to_split: Dict[str, str] = {}
        for split, filename in self._SPLIT_FILES.items():
            path = self.protocol_dir / filename
            if not path.is_file():
                raise FileNotFoundError(f"LibriSeVoc protocol file not found: {path}")
            source_ids: List[str] = []
            seen = set()
            for line_number, line in enumerate(
                path.read_text(encoding="utf-8-sig").splitlines(), 1
            ):
                entry = line.strip()
                if not entry:
                    continue
                try:
                    source_id = self._parse_source_id(
                        entry, f"{filename}:{line_number}"
                    )
                except ValueError as exc:
                    raise ValueError(f"{path}:{line_number}: {exc}") from exc
                if source_id in seen:
                    raise ValueError(
                        f"Duplicate source utterance {source_id!r} in {path}:{line_number}"
                    )
                prior_split = source_to_split.get(source_id)
                if prior_split is not None:
                    raise ValueError(
                        f"Source utterance {source_id!r} occurs in both "
                        f"{prior_split} and {split} protocols"
                    )
                seen.add(source_id)
                source_to_split[source_id] = split
                source_ids.append(source_id)
            if not source_ids:
                raise ValueError(f"LibriSeVoc protocol file is empty: {path}")
            protocols[split] = source_ids

        logging.info(
            "Loaded LibriSeVoc protocols from %s: %s",
            self.protocol_dir,
            {split: len(ids) for split, ids in protocols.items()},
        )
        return protocols

    @classmethod
    def _parse_audio_file(cls, condition: str, path: Path) -> Tuple[str, str]:
        """Return (source utterance ID, original filename stem)."""
        pattern = cls._ORIGINAL_FILE_RE if condition == "gt" else cls._RECON_FILE_RE
        match = pattern.fullmatch(path.name)
        if match is None:
            expected = (
                "<source_utterance_id>.wav"
                if condition == "gt"
                else "<source_utterance_id>_gen.wav"
            )
            raise ValueError(
                f"Malformed LibriSeVoc WAV filename in condition {condition!r}: "
                f"{path.name!r}; expected {expected}"
            )
        return match.group("id"), path.stem

    def _discover(self, protocols: Dict[str, List[str]]) -> pd.DataFrame:
        """Discover files, enforce protocol membership, and report missing files.

        Args:
            protocols: Validated source IDs for each official partition.

        Returns:
            Metadata rows for files in the requested selection.
        """
        if not self.corpus_dir.is_dir():
            raise FileNotFoundError(
                f"LibriSeVoc corpus directory not found: {self.corpus_dir}"
            )

        source_to_split = {
            source_id: split
            for split, source_ids in protocols.items()
            for source_id in source_ids
        }
        selected_splits = tuple(protocols) if self.subset == "all" else (self.subset,)
        selected_sources = {
            source_id for split in selected_splits for source_id in protocols[split]
        }
        rows: List[Dict[str, object]] = []
        found = set()

        for condition in self._CONDITIONS:
            condition_dir = self.corpus_dir / condition
            paths = []
            if condition_dir.is_dir():
                paths = sorted(
                    path
                    for path in condition_dir.iterdir()
                    if path.is_file() and path.suffix.lower() == ".wav"
                )
            else:
                logging.warning(
                    "LibriSeVoc condition directory is missing: %s", condition_dir
                )

            for path in paths:
                source_id, original_segment = self._parse_audio_file(condition, path)
                split = source_to_split.get(source_id)
                if split is None:
                    raise ValueError(
                        f"LibriSeVoc recording has no released split assignment: {path}"
                    )
                pair = (condition, source_id)
                if pair in found:
                    raise ValueError(
                        f"Duplicate LibriSeVoc recording for condition {condition!r}, "
                        f"source {source_id!r}: {path}"
                    )
                found.add(pair)
                if split not in selected_splits:
                    continue

                speaker = f"libri-{source_id.split('_', maxsplit=1)[0]}"
                segment_id = f"{self.dataset_name()}-{condition}-{source_id}"
                if self.use_kaldi_ids:
                    segment_id = f"{speaker}-{segment_id}"
                is_original = condition == "gt"
                vocoder = None if is_original else self._VOCODERS[condition]
                rows.append(
                    {
                        "id": segment_id,
                        "storage_path": str(path.resolve()),
                        "speaker": speaker,
                        "duration": None,
                        "subset": split,
                        "dataset": self.dataset_name(),
                        "corpusid": self.dataset_name(),
                        "condition": condition,
                        "source_utterance_id": source_id,
                        "original_segment": original_segment,
                        "language": "eng",
                        "source_type": "read_speech",
                        "spoof_det": "bonafide",
                        "original_spoof_det": "bonafide" if is_original else "spoof",
                        "spoof_system": None,
                        "spoof_method": None,
                        "spoof_access": None,
                        "acoustic_system": None,
                        "vocoder": vocoder,
                        "vocoder_resynth": "N" if is_original else "Y",
                        "neural_codec_resynth": "N",
                        "neural_codec_type": None,
                        "original_bandwidth": None,
                        "sample_freq": None,
                    }
                )

        missing_counts = {
            (split, condition): sum(
                (condition, source_id) not in found for source_id in protocols[split]
            )
            for split in selected_splits
            for condition in self._CONDITIONS
        }
        missing_counts = {key: count for key, count in missing_counts.items() if count}
        if missing_counts:
            for (split, condition), count in sorted(missing_counts.items()):
                logging.warning(
                    "Missing %d expected LibriSeVoc recordings for split=%s, condition=%s",
                    count,
                    split,
                    condition,
                )

        if not rows:
            raise ValueError(
                f"No LibriSeVoc recordings found for subset {self.subset!r}"
            )
        frame = pd.DataFrame(rows)
        duplicate_ids = frame.loc[frame.id.duplicated(keep=False), "id"]
        if not duplicate_ids.empty:
            raise ValueError(
                "Generated duplicate LibriSeVoc recording IDs: "
                f"{duplicate_ids.drop_duplicates().head(5).tolist()}"
            )
        logging.info(
            "Discovered %d LibriSeVoc recordings; counts by condition: %s",
            len(frame),
            frame.condition.value_counts().sort_index().to_dict(),
        )
        return frame.sort_values("id", kind="stable").reset_index(drop=True)

    def _inspect_recordings(self, recordings: RecordingSet) -> None:
        """Read native duration and sample rate with bounded parallelism.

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
                        f"Could not inspect LibriSeVoc audio file: {path}"
                    ) from file_exc
            raise RuntimeError("Failed to inspect LibriSeVoc recordings") from exc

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
    def _class_info(values: pd.Series) -> ClassInfo:
        """Return a deterministic class vocabulary without missing values."""
        labels = sorted(values.dropna().astype(str).unique())
        return ClassInfo(pd.DataFrame({"id": labels}))

    @staticmethod
    def _make_key(frame: pd.DataFrame) -> TrialKey:
        """Create a source-original versus reconstruction trial key."""
        ordered = frame.sort_index(kind="stable")
        targets = ordered["vocoder_resynth"].eq("N").to_numpy()[None, :]
        return TrialKey(
            model_set=["non_resynth"],
            seg_set=ordered["id"].to_numpy(),
            tar=targets,
            non=~targets,
        )

    def _make_trials(self, segments: SegmentSet) -> Dict[str, TrialKey]:
        """Create overall and per-vocoder keys for dev/eval partitions."""
        trials: Dict[str, TrialKey] = {}
        frame = segments.df
        key_splits = ("dev", "eval") if self.subset == "all" else (self.subset,)
        for split in key_splits:
            if split == "train":
                continue
            part = frame.loc[frame.subset.eq(split)]
            originals = part.loc[part.vocoder_resynth.eq("N")]
            reconstructions = part.loc[part.vocoder_resynth.eq("Y")]
            if not originals.empty and not reconstructions.empty:
                trials[f"trials_vocoder_resynth_{split}"] = self._make_key(part)
            else:
                logging.warning(
                    "Skipping LibriSeVoc reconstruction key for %s: "
                    "%d originals and %d reconstructions available",
                    split,
                    len(originals),
                    len(reconstructions),
                )
            for condition in sorted(reconstructions.condition.unique()):
                selected = part.loc[
                    part.condition.eq("gt") | part.condition.eq(condition)
                ]
                selected_originals = selected.loc[selected.vocoder_resynth.eq("N")]
                selected_reconstructions = selected.loc[
                    selected.vocoder_resynth.eq("Y")
                ]
                if selected_originals.empty or selected_reconstructions.empty:
                    logging.warning(
                        "Skipping LibriSeVoc %s/%s reconstruction key: "
                        "%d originals and %d reconstructions available",
                        split,
                        condition,
                        len(selected_originals),
                        len(selected_reconstructions),
                    )
                    continue
                trials[f"trials_vocoder_resynth_{split}_{condition}"] = self._make_key(
                    selected
                )
        return trials

    def _prepare(self) -> None:
        """Build and save LibriSeVoc metadata and reconstruction protocols."""
        protocols = self._read_protocols()
        metadata = self._discover(protocols)
        recordings = RecordingSet(metadata[["id", "storage_path"]].copy())
        try:
            self._inspect_recordings(recordings)
        except Exception as exc:
            raise RuntimeError(f"Failed to inspect LibriSeVoc audio: {exc}") from exc
        recordings.sort()
        if self.target_sample_freq is not None:
            recordings["target_sample_freq"] = self.target_sample_freq

        metadata = metadata.set_index("id").loc[recordings.index].reset_index()
        metadata["duration"] = recordings["duration"].to_numpy(dtype=float)
        metadata["sample_freq"] = recordings["sample_freq"].to_numpy(dtype=float)
        metadata["original_bandwidth"] = metadata["sample_freq"] / 2
        segment_columns = [
            "id",
            "speaker",
            "duration",
            "subset",
            "dataset",
            "corpusid",
            "condition",
            "source_utterance_id",
            "original_segment",
            "language",
            "source_type",
            "spoof_det",
            "original_spoof_det",
            "spoof_system",
            "spoof_method",
            "spoof_access",
            "acoustic_system",
            "vocoder",
            "vocoder_resynth",
            "neural_codec_resynth",
            "neural_codec_type",
            "original_bandwidth",
        ]
        segments = SegmentSet(metadata[segment_columns].copy())
        segments.sort()

        classes = {
            column: self._class_info(segments[column])
            for column in (
                "speaker",
                "language",
                "source_type",
                "condition",
                "spoof_det",
                "original_spoof_det",
                "vocoder",
                "vocoder_resynth",
                "neural_codec_resynth",
            )
            if segments[column].notna().any()
        }
        trials = self._make_trials(segments)
        classes.update(
            add_component_usage(
                segments,
                neural_codec_default="N",
                known_originals=segments["vocoder_resynth"].eq("N"),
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
            "Prepared %d LibriSeVoc recordings for subset=%s; speakers=%d, "
            "duration=%.2f hours, sample rates=%s, labels=%s, trials=%s",
            len(segments),
            self.subset,
            segments.df.speaker.nunique(),
            segments.df.duration.sum() / 3600,
            sorted(recordings.df.sample_freq.unique().tolist()),
            segments.df.original_spoof_det.value_counts().to_dict(),
            sorted(trials),
        )
