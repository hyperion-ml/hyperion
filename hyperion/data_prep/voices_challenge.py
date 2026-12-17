"""
Copyright 2025 Johns Hopkins University  (Author: Jesus Villalba)
Apache 2.0  (http://www.apache.org/licenses/LICENSE-2.0)
"""

import logging
import re
from concurrent.futures import ThreadPoolExecutor
from itertools import zip_longest
from pathlib import Path
from typing import Iterator, Optional

import numpy as np
import pandas as pd
import soundfile as sf
from jsonargparse import ArgumentParser

from ..utils import ClassInfo, EnrollmentMap, HyperDataset, RecordingSet, SegmentSet
from ..utils.misc import PathLike
from ..utils.trial_key import TrialKey
from .data_prep import DataPrep

_VOICES_FILENAME = re.compile(
    r"Lab41-SRI-VOiCES-(?P<room>src|rm[0-9]+)-"
    r"(?:(?P<distractor>[A-Za-z0-9]+)-)?sp(?P<speaker>[0-9]+)-"
    r"(?P<chapter_id>ch[0-9]+)-(?P<chapter_segment>sg[0-9]+)"
    r"(?:-(?P<mic_id>mc[0-9]+)-(?P<mic_type>[A-Za-z0-9]+)-"
    r"(?P<mic_position>[A-Za-z0-9]+)-dg(?P<angle>[0-9]+))?\.wav"
)
_EVAL_RELEASE = "VOiCES_challenge_2019_post-eval-release"
_EVAL_SID = "VOiCES_challenge_2019_eval.SID"


class VoicesChallengeDataPrep(DataPrep):
    """Prepare the official VOiCES 2019 speaker-recognition protocol.

    A bundle can contain the full challenge subset or one protocol partition.

    Attributes:
        corpus_dir (Path): Root of the extracted VOiCES challenge release.
        output_dir (Path): Destination for the saved HyperDataset.
        subset (str): Official speaker-recognition subset, `dev` or `eval`.
        use_kaldi_ids (bool): Whether to prefix segment IDs with the speaker ID.
        target_sample_freq (Optional[int]): Downstream audio resampling rate.
        num_threads (int): Workers used to inspect WAV headers.
        partition (Optional[str]): Enrollment or test, or None for the full subset.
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
            raise ValueError(
                f"VOiCES Challenge subset must be dev or eval, got {subset!r}"
            )
        if num_threads < 1:
            raise ValueError("num_threads must be at least 1")
        if partition not in (None, "enrollment", "test"):
            raise ValueError(
                f"VOiCES Challenge partition must be enrollment or test, got {partition!r}"
            )
        super().__init__(
            corpus_dir, output_dir, use_kaldi_ids, target_sample_freq, num_threads
        )
        self.subset = subset
        self.partition = partition

    @staticmethod
    def dataset_name() -> str:
        """Return the registered CLI name."""
        return "voices_challenge"

    @staticmethod
    def add_class_args(parser: ArgumentParser) -> None:
        """Add arguments for the official speaker-recognition subsets.

        Args:
            parser: Parser to extend.
        """
        DataPrep.add_class_args(parser)
        parser.add_argument(
            "--subset",
            required=True,
            choices=("dev", "eval"),
            help="Official VOiCES Challenge speaker-recognition subset.",
        )
        parser.add_argument(
            "--partition",
            choices=("enrollment", "test"),
            default=None,
            help="Prepare one enrollment or test partition. Default: full subset.",
        )

    @staticmethod
    def _read_list(path: Path, columns: int) -> Iterator[tuple[str, ...]]:
        """Read an official whitespace-separated list with a fixed row width.

        Args:
            path: Path to an official release file.
            columns: Expected number of fields per nonempty row.

        Returns:
            Iterator over release rows.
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

    def _read_audio(
        self, audio_dir: Path, enroll_files: list[str], test_files: list[str]
    ) -> pd.DataFrame:
        """Resolve listed audio and recover source metadata for one subset.

        Args:
            audio_dir: Speaker_Recognition directory containing the WAVs.
            enroll_files: Released relative WAV paths used for enrollment.
            test_files: Released relative WAV paths used for testing.

        Returns:
            Segment and recording metadata with release paths and final IDs.
        """
        names = None
        map_file = self.corpus_dir / _EVAL_RELEASE / f"{_EVAL_SID}.map"
        if self.subset == "eval":
            rows = list(self._read_list(map_file, 2))
            names = dict(rows)
            if len(names) != len(rows):
                raise ValueError(f"Duplicate evaluation recording IDs in {map_file}")

        rows = []
        for partition, files in (("enroll", enroll_files), ("test", test_files)):
            for filename in files:
                relative = Path(filename)
                if (
                    not relative.parts
                    or relative.parts[0] != f"sid_{self.subset}"
                    or ".." in relative.parts
                    or relative.suffix != ".wav"
                ):
                    raise ValueError(
                        f"Unexpected VOiCES {self.subset} path: {filename}"
                    )
                release_id = relative.stem
                original = relative.name if names is None else names.get(release_id)
                if original is None:
                    raise ValueError(f"No entry in {map_file} for {release_id}")
                match = _VOICES_FILENAME.fullmatch(original)
                if match is None:
                    raise ValueError(
                        f"Invalid VOiCES source filename for {release_id}: {original}"
                    )
                metadata = match.groupdict()
                speaker = f"libri-{int(metadata['speaker'])}"
                segment_id = (
                    f"{speaker}-{release_id}" if self.use_kaldi_ids else release_id
                )
                metadata.update(
                    id=segment_id,
                    speaker=speaker,
                    source_recording_id=Path(original).stem,
                    partition=partition,
                    storage_path=str(audio_dir / relative),
                    release_path=filename,
                )
                rows.append(metadata)

        audio = pd.DataFrame(rows)
        duplicates = audio["id"].duplicated()
        if duplicates.any():
            ids = audio.loc[duplicates, "id"].head().tolist()
            raise ValueError(
                f"Duplicate VOiCES segment IDs across the release lists: {ids}"
            )
        return audio.sort_values("id").reset_index(drop=True)

    @staticmethod
    def _wav_info(recording: tuple[str, str]) -> tuple[float, int]:
        """Read the stored duration and native rate of a protocol WAV.

        Args:
            recording: Final recording ID and local storage path.

        Returns:
            Duration in seconds and sample rate in Hz.
        """
        recording_id, filename = recording
        try:
            info = sf.info(filename)
        except (OSError, RuntimeError) as error:
            message = f"Cannot read VOiCES recording {recording_id}: {filename}"
            if not Path(filename).exists():
                raise FileNotFoundError(message) from error
            raise ValueError(message) from error
        if info.frames <= 0 or info.samplerate <= 0:
            raise ValueError(
                f"Empty or invalid VOiCES recording {recording_id}: {filename}"
            )
        return info.frames / info.samplerate, info.samplerate

    def _make_trial_key(
        self,
        trial_file: Path,
        key_file: Path,
        model_ids: list[str],
        test_ids: dict[str, str],
    ) -> TrialKey:
        """Stream and validate the listed trials into a dense key.

        Args:
            trial_file: Official unlabeled trial list.
            key_file: Official labeled trial list.
            model_ids: Released enrollment model IDs.
            test_ids: Released test WAV paths mapped to final segment IDs.

        Returns:
            Trial key containing exactly the listed pairs and labels.
        """
        model_index = {model: i for i, model in enumerate(model_ids)}
        test_index = {path: i for i, path in enumerate(test_ids)}
        shape = (len(model_ids), len(test_ids))
        target = np.zeros(shape, dtype=bool)
        nontarget = np.zeros(shape, dtype=bool)
        for trial, key in zip_longest(
            self._read_list(trial_file, 2), self._read_list(key_file, 3)
        ):
            if key is None or trial is None:
                raise ValueError(
                    f"Different trial counts in {trial_file} and {key_file}"
                )
            model, path, label = key
            if self.subset == "eval" and "/" not in path:
                path = f"sid_eval/{path}"
            if trial != (model, path):
                raise ValueError(
                    f"Mismatched VOiCES trial in {trial_file} and {key_file}: {trial!r} vs {key!r}"
                )
            if model not in model_index or path not in test_index:
                raise ValueError(
                    f"Unknown VOiCES model or test segment in {key_file}: {model} {path}"
                )
            i, j = model_index[model], test_index[path]
            if target[i, j] or nontarget[i, j]:
                raise ValueError(
                    f"Duplicate VOiCES trial in {key_file}: {model} {path}"
                )
            if label == "tgt":
                target[i, j] = True
            elif label == "imp":
                nontarget[i, j] = True
            else:
                raise ValueError(f"Unknown VOiCES trial label {label!r} in {key_file}")
        if not (target.any() or nontarget.any()):
            raise ValueError(f"No VOiCES trials found in {key_file}")
        return TrialKey(model_ids, list(test_ids.values()), target, nontarget)

    def _prepare(self) -> None:
        """Save the selected speaker-recognition protocol as a HyperDataset."""
        logging.info(
            "Preparing VOiCES Challenge %s %s",
            self.subset,
            self.partition or "full subset",
        )
        if self.subset == "dev":
            audio_dir = (
                self.corpus_dir.absolute() / "Development_Data/Speaker_Recognition"
            )
            lists = audio_dir / "sid_dev_lists_and_keys"
            key_file = lists / "dev-trial-keys.lst"
        else:
            audio_dir = self.corpus_dir.absolute() / "Speaker_Recognition"
            lists = audio_dir / "sid_eval_lists"
            key_file = self.corpus_dir / _EVAL_RELEASE / f"{_EVAL_SID}.trial-keys.lst"

        enroll_rows = list(self._read_list(lists / f"{self.subset}-enroll.lst", 2))
        if not enroll_rows:
            raise ValueError(f"Empty VOiCES {self.subset} enrollment list in {lists}")
        if len(enroll_rows) != len(set(enroll_rows)):
            raise ValueError(
                f"Duplicate VOiCES {self.subset} enrollment pairs in {lists}"
            )

        enroll_files = []
        if self.partition != "test":
            # An enrollment WAV may be referenced by more than one model.
            enroll_files = list(dict.fromkeys(path for _, path in enroll_rows))
        test_files = []
        if self.partition != "enrollment":
            test_files = [
                row[0] for row in self._read_list(lists / f"{self.subset}-test.lst", 1)
            ]
            if not test_files:
                raise ValueError(f"Empty VOiCES {self.subset} test list in {lists}")

        audio = self._read_audio(audio_dir, enroll_files, test_files)
        segment_ids = dict(zip(audio["release_path"], audio["id"]))
        enrollments = {}
        if enroll_files:
            enrollments["enrollment"] = EnrollmentMap(
                pd.DataFrame(
                    [(model, segment_ids[path]) for model, path in enroll_rows],
                    columns=["modelid", "segmentid"],
                )
            )

        with ThreadPoolExecutor(max_workers=self.num_threads) as workers:
            audio["duration"], audio["sample_freq"] = zip(
                *workers.map(self._wav_info, zip(audio["id"], audio["storage_path"]))
            )
        recordings = RecordingSet(
            audio[["id", "storage_path", "duration", "sample_freq"]].copy()
        )
        if self.target_sample_freq is not None:
            recordings["target_sample_freq"] = self.target_sample_freq

        segments = audio.drop(columns=["storage_path", "sample_freq", "release_path"])
        segments.insert(0, "id", segments.pop("id"))
        segments["original_bandwidth"] = audio["sample_freq"] / 2
        segments["corpusid"] = "voices"
        segments["dataset"] = self.dataset_name()
        segments["subset"] = self.subset
        segments["source_type"] = "read_speech"
        segments["language"] = "eng"

        trials = {}
        model_ids = sorted({model for model, _ in enroll_rows})
        if test_files:
            key = self._make_trial_key(
                lists / f"{self.subset}-trial.lst",
                key_file,
                model_ids,
                {path: segment_ids[path] for path in test_files},
            )
            trials["trials"] = key
            logging.info(
                "VOiCES %s: %d targets and %d nontargets",
                self.subset,
                key.tar.sum(),
                key.non.sum(),
            )
        HyperDataset(
            segments=SegmentSet(segments),
            recordings=recordings,
            classes={
                "speaker": ClassInfo(
                    pd.DataFrame({"id": sorted(segments["speaker"].unique())})
                ),
                "language": ClassInfo(pd.DataFrame({"id": ["eng"]})),
            },
            enrollments=enrollments,
            trials=trials,
        ).save(self.output_dir)
        logging.info(
            "Prepared %d VOiCES %s segments for a protocol with %d enrollment models",
            len(segments),
            self.subset,
            len(model_ids),
        )
