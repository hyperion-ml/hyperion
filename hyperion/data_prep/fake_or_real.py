"""Data preparation for the Fake-or-Real speech spoofing corpus."""

import logging
from collections import Counter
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


class FakeOrRealDataPrep(DataPrep):
    """Prepare the supplied Fake-or-Real directory splits as a HyperDataset.

    Labels come from the ``fake`` and ``real`` directories. Audio is referenced
    in place and inspected without changing its native format or channel count.

    Attributes:
        corpus_dir (Path): Root of the ``for-original`` corpus.
        subset (str): Requested ``train``, ``dev``, ``eval``, or ``all`` split.
        output_dir (Path): Destination for the saved HyperDataset bundle.
        use_kaldi_ids (bool): Unsupported because speaker IDs are unavailable.
        target_sample_freq (Optional[int]): Optional downstream resampling rate.
        num_threads (int): Workers used to inspect recordings.
    """

    _SPLITS = {"train": "training", "dev": "validation", "eval": "testing"}
    _SUBSETS = ("train", "dev", "eval", "all")
    _CLASSES = ("fake", "real")
    _AUDIO_SUFFIXES = {".wav", ".mp3"}
    _EXCLUDED_FILES = {
        ("validation", "fake"): frozenset({"file16165.mp3", "file31606.mp3"}),
        (
            "training",
            "fake",
        ): frozenset(
            {
                "file13424.mp3",
                "file15746.mp3",
                "file16643.mp3",
                "file17407.mp3",
                "file17450.mp3",
                "file19851.mp3",
                "file27206.mp3",
                "file27643.mp3",
                "file27839.mp3",
                "file30959.mp3",
                "file31017.mp3",
                "file32972.mp3",
                "file5323.mp3",
                "file9875.mp3",
            }
        ),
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
        if subset not in self._SUBSETS:
            raise ValueError(f"subset must be one of {self._SUBSETS}, got {subset!r}")
        if use_kaldi_ids:
            raise ValueError(
                "--use-kaldi-ids is unavailable for Fake-or-Real because speaker "
                "identities are not provided"
            )
        if num_threads < 1:
            raise ValueError("num_threads must be at least 1")
        super().__init__(
            corpus_dir,
            output_dir,
            use_kaldi_ids=False,
            target_sample_freq=target_sample_freq,
            num_threads=num_threads,
        )
        self.subset = subset

    @staticmethod
    def dataset_name() -> str:
        """Return the registered CLI dataset name."""
        return "fake_or_real"

    @staticmethod
    def add_class_args(parser: ArgumentParser) -> None:
        """Add shared and Fake-or-Real-specific command-line arguments.

        Args:
            parser: Parser to extend.
        """
        DataPrep.add_class_args(parser)
        parser.add_argument(
            "--subset",
            choices=FakeOrRealDataPrep._SUBSETS,
            default="all",
            help="Supplied corpus split to prepare, or all three splits together.",
        )

    def _selected_splits(self) -> List[str]:
        """Return normalized/source split pairs in deterministic order."""
        if self.subset == "all":
            return list(self._SPLITS.items())
        return [(self.subset, self._SPLITS[self.subset])]

    def _discover_audio(self) -> pd.DataFrame:
        """Discover audio and construct stable IDs and directory-based labels.

        Returns:
            A sorted frame containing IDs, paths, split names, and labels.
        """
        rows = []
        for subset, source_split in self._selected_splits():
            for label in self._CLASSES:
                audio_dir = self.corpus_dir / source_split / label
                if not audio_dir.is_dir():
                    raise FileNotFoundError(
                        f"Required Fake-or-Real input directory is missing: {audio_dir}"
                    )
                files = sorted(
                    path
                    for path in audio_dir.rglob("*")
                    if path.is_file() and path.suffix.lower() in self._AUDIO_SUFFIXES
                )
                excluded = self._EXCLUDED_FILES.get((source_split, label), set())
                excluded_paths = [path for path in files if path.name in excluded]
                if excluded_paths:
                    logging.warning(
                        "Excluding known invalid Fake-or-Real files from %s/%s: %s",
                        source_split,
                        label,
                        [path.name for path in excluded_paths],
                    )
                    files = [path for path in files if path.name not in excluded]
                if not files:
                    raise ValueError(
                        f"No usable WAV or MP3 audio found in required directory: "
                        f"{audio_dir}"
                    )
                for path in files:
                    relative_path = path.relative_to(audio_dir).as_posix()
                    encoded_path = quote(relative_path, safe="-_.")
                    recording_id = (
                        f"{self.dataset_name()}-{subset}-{label}-{encoded_path}"
                    )
                    rows.append(
                        {
                            "id": recording_id,
                            "storage_path": str(path.resolve()),
                            "subset": subset,
                            "label": label,
                            "extension": path.suffix.lower(),
                        }
                    )

        frame = pd.DataFrame(rows)
        duplicates = frame.loc[frame.id.duplicated(keep=False), "id"].tolist()
        if duplicates:
            raise ValueError(f"Duplicate generated Fake-or-Real IDs: {duplicates[:5]}")
        return frame.sort_values("id", kind="stable").reset_index(drop=True)

    def _inspect_recordings(self, recordings: RecordingSet) -> None:
        """Measure native rate/duration and identify unreadable files on failure."""
        try:
            recordings.get_durations(self.num_threads)
        except Exception as exc:
            # The shared parallel inspector reports the underlying decoder error,
            # but not always the path. Probe individually only on failure.
            import soundfile as sf
            import torchaudio

            for path in recordings["storage_path"]:
                try:
                    suffix = Path(path).suffix.lower()
                    if suffix == ".wav":
                        sf.info(path)
                    else:
                        torchaudio.info(path)
                except Exception as file_exc:
                    raise RuntimeError(
                        f"Could not inspect Fake-or-Real audio file: {path}"
                    ) from file_exc
            raise RuntimeError(
                "Failed to inspect Fake-or-Real audio recordings"
            ) from exc

    @staticmethod
    def _make_class_info(values: List[str]) -> ClassInfo:
        """Build deterministically indexed class metadata."""
        return ClassInfo(pd.DataFrame({"id": sorted(values)}))

    @staticmethod
    def _make_trials(segments: SegmentSet) -> TrialKey:
        """Build bona-fide versus spoof detection trials for one split.

        Args:
            segments: Evaluated segments restricted to one split.

        Returns:
            A single-model binary detection key.
        """
        ordered = segments.df.sort_index()
        targets = ordered["spoof_det"].to_numpy() == "bonafide"
        tar = targets[None, :]
        return TrialKey(
            model_set=["bonafide"],
            seg_set=ordered.index.to_numpy(),
            tar=tar,
            non=~tar,
        )

    def _prepare(self) -> None:
        """Create and save recordings, segments, classes, and evaluation keys."""
        if not self.corpus_dir.is_dir():
            raise FileNotFoundError(
                f"Fake-or-Real corpus directory not found: {self.corpus_dir}"
            )
        logging.info(
            "Preparing Fake-or-Real subsets: %s",
            [x[0] for x in self._selected_splits()],
        )

        metadata = self._discover_audio()
        recording_data = metadata[["id", "storage_path"]].copy()
        recordings = RecordingSet(recording_data)
        self._inspect_recordings(recordings)
        recordings.sort()
        if self.target_sample_freq is not None:
            recordings["target_sample_freq"] = self.target_sample_freq

        recording_frame = recordings.df
        segment_data = metadata.set_index("id").loc[recording_frame.index].reset_index()
        segment_data["duration"] = recording_frame["duration"].to_numpy()
        segment_data["spoof_det"] = np.where(
            segment_data["label"] == "fake", "spoof", "bonafide"
        )
        segment_data["spoof_method"] = pd.Series(
            np.where(segment_data["label"] == "fake", "TTS", None), dtype="string"
        )
        segment_data["spoof_access"] = pd.Series(
            np.where(segment_data["label"] == "fake", "LA", None), dtype="string"
        )
        segment_data["language"] = "eng"
        segment_data["dataset"] = self.dataset_name()
        segment_data["corpusid"] = self.dataset_name()
        segment_data["original_bandwidth"] = (
            recording_frame["sample_freq"].astype(float).to_numpy() / 2
        )
        segment_data.drop(columns=["label", "extension", "storage_path"], inplace=True)
        segments = SegmentSet(segment_data)
        segments.sort()

        classes: Dict[str, ClassInfo] = {
            "spoof_det": self._make_class_info(["bonafide", "spoof"]),
            "spoof_method": self._make_class_info(["TTS"]),
            "spoof_access": self._make_class_info(["LA"]),
            "language": self._make_class_info(["eng"]),
        }
        trials = {}
        for subset in ("dev", "eval"):
            subset_segments = segments.filter(
                predicate=lambda frame: frame["subset"] == subset
            )
            if len(subset_segments):
                trials[f"trials_{subset}"] = self._make_trials(subset_segments)

        classes.update(
            add_component_usage(
                segments, known_originals=segments["spoof_det"].eq("bonafide")
            )
        )
        dataset = HyperDataset(
            segments,
            classes=classes,
            recordings=recordings,
            trials=trials,
            sparse_trials=False,
        )
        dataset.save(self.output_dir)

        counts = metadata.groupby(["subset", "label", "extension"]).size().to_dict()
        sample_rates = Counter(recordings["sample_freq"].astype(int).tolist())
        trial_counts = {name: len(key.seg_set) for name, key in trials.items()}
        logging.info(
            "Prepared %d Fake-or-Real recordings/segments (%s); %.2f hours; "
            "sample rates=%s; trials=%s",
            len(segments),
            counts,
            segments["duration"].sum() / 3600,
            dict(sorted(sample_rates.items())),
            trial_counts,
        )
