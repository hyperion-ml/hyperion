"""Prepare CN-Celeb1 development audio and official evaluation bundles."""

import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterator, Optional

import numpy as np
import pandas as pd
from jsonargparse import ArgumentParser

from ..utils import (
    ClassInfo,
    EnrollmentMap,
    HyperDataset,
    PathLike,
    RecordingSet,
    SegmentSet,
    TrialKey,
)
from ._cnceleb import _CLIP_NAME, _CORPUS_ID, _SPEAKER_ID, _CNCelebTraining, _flac_info
from .data_prep import DataPrep


class CNCeleb1DataPrep(_CNCelebTraining, DataPrep):
    """Prepare the CN-Celeb1 dev split or one side of its evaluation protocol.

    Attributes:
        corpus_dir (Path): Root of the CN-Celeb1 FLAC release.
        output_dir (Path): Destination for manifests and concat lists.
        subset (str): Release split, dev or eval.
        partition (Optional[str]): Evaluation side, enrollment or test.
        cat_sessions (bool): Whether to concatenate dev clips within each session.
        use_kaldi_ids (bool): Shared option. IDs always include the speaker ID.
        target_sample_freq (Optional[int]): Optional downstream resampling rate.
        num_threads (int): Workers used to inspect FLAC headers.
    """

    speaker_list = "dev/dev.lst"
    release_name = "CN-Celeb1"

    def __init__(
        self,
        corpus_dir: PathLike,
        output_dir: PathLike,
        subset: str,
        partition: Optional[str] = None,
        cat_sessions: bool = False,
        use_kaldi_ids: bool = False,
        target_sample_freq: Optional[int] = None,
        num_threads: int = 10,
    ) -> None:
        if subset not in ("dev", "eval"):
            raise ValueError(f"CN-Celeb1 subset must be dev or eval, got {subset!r}")
        if subset == "dev" and partition is not None:
            raise ValueError(
                "CN-Celeb1 dev does not have enrollment or test partitions"
            )
        if subset == "eval" and partition not in ("enrollment", "test"):
            raise ValueError("CN-Celeb1 eval requires --partition enrollment or test")
        if subset == "eval" and cat_sessions:
            raise ValueError("CN-Celeb1 --cat-sessions applies only to dev")
        super().__init__(
            corpus_dir,
            output_dir,
            cat_sessions,
            use_kaldi_ids,
            target_sample_freq,
            num_threads,
        )
        self.subset = subset
        self.partition = partition

    @staticmethod
    def dataset_name() -> str:
        """Return the registered CLI name."""
        return "cnceleb1"

    @staticmethod
    def add_class_args(parser: ArgumentParser) -> None:
        """Add the release split and evaluation partition options.

        Args:
            parser: Parser to extend.
        """
        _CNCelebTraining.add_class_args(parser)
        parser.add_argument("--subset", required=True, choices=("dev", "eval"))
        parser.add_argument(
            "--partition",
            choices=("enrollment", "test"),
            help="Required for the eval subset.",
        )

    @staticmethod
    def _read_rows(path: Path, fields: Optional[int] = None) -> Iterator[list[str]]:
        """Read whitespace-separated release rows.

        Args:
            path: Release list or map.
            fields: Exact row width, if fixed.

        Returns:
            Iterator over nonempty rows.
        """
        with path.open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, start=1):
                row = line.split()
                if row:
                    if fields is not None and len(row) != fields:
                        raise ValueError(f"Expected {fields} fields in {path}:{number}")
                    yield row

    @staticmethod
    def _released_flac(value: str, folder: str) -> Path:
        """Resolve a release-relative WAV name to its local FLAC name.

        Args:
            value: Path as listed in the protocol.
            folder: Required immediate parent directory.

        Returns:
            Validated, release-relative FLAC path.
        """
        path = Path(value)
        if (
            len(path.parts) != 2
            or path.parts[0] != folder
            or path.suffix
            not in (
                ".wav",
                ".flac",
            )
        ):
            raise ValueError(f"Unexpected CN-Celeb1 path for {folder}: {value!r}")
        return path.with_suffix(".flac")

    def _enrollment_spec(self, lists: Path) -> dict[str, Path]:
        """Read enrollment model IDs and their released audio paths.

        Args:
            lists: Evaluation protocol directory.

        Returns:
            Mapping from model ID to the equivalent FLAC path.
        """
        path = lists / "enroll.lst"
        enroll = {}
        for model, audio in self._read_rows(path, 2):
            speaker, _, suffix = model.partition("-")
            flac = self._released_flac(audio, "enroll")
            if (
                _SPEAKER_ID.fullmatch(speaker) is None
                or suffix != "enroll"
                or flac.stem != model
            ):
                raise ValueError(
                    f"Invalid CN-Celeb1 enrollment pair in {path}: {model} {audio}"
                )
            if model in enroll:
                raise ValueError(f"Duplicate CN-Celeb1 model in {path}: {model}")
            enroll[model] = flac
        if not enroll:
            raise ValueError(f"No CN-Celeb1 enrollment models in {path}")
        return enroll

    def _enrollment_metadata(
        self, path: Path, enroll: dict[str, Path]
    ) -> dict[str, tuple[Optional[str], Optional[str]]]:
        """Derive genre and session labels shared by an enrollment's source clips.

        Args:
            path: Released enroll.map file.
            enroll: Enrollment model IDs from the release list.

        Returns:
            Genre and session labels by model, with ambiguous fields unset.
        """
        metadata = {}
        for model, *clips in self._read_rows(path):
            if model not in enroll or model in metadata or not clips:
                raise ValueError(
                    f"Invalid CN-Celeb1 enrollment sources in {path}: {model}"
                )
            genres, sessions = set(), set()
            speaker = model.split("-", 1)[0]
            for clip in clips:
                flac = self._released_flac(clip, speaker)
                match = _CLIP_NAME.fullmatch(flac.name)
                if match is None:
                    raise ValueError(f"Invalid CN-Celeb1 source clip in {path}: {clip}")
                genre, session, _ = match.groups()
                genres.add(genre)
                sessions.add((genre, session))
            metadata[model] = (
                next(iter(genres)) if len(genres) == 1 else None,
                next(iter(sessions))[1] if len(sessions) == 1 else None,
            )
        if missing := enroll.keys() - metadata.keys():
            raise ValueError(
                f"Missing CN-Celeb1 enrollment sources in {path}: {sorted(missing)[:5]}"
            )
        return metadata

    def _trial_key(
        self, path: Path, models: list[str], tests: dict[str, str]
    ) -> TrialKey:
        """Read the official labeled trials into boolean masks.

        Args:
            path: Official trials.lst file.
            models: Model IDs from enroll.lst.
            tests: Mapping from released test paths to output segment IDs.

        Returns:
            Trial key containing the listed pairs and labels.
        """
        model_index = {model: i for i, model in enumerate(models)}
        test_index = {audio: i for i, audio in enumerate(tests)}
        target = np.zeros((len(models), len(tests)), dtype=bool)
        nontarget = np.zeros_like(target)
        for model, audio, label in self._read_rows(path, 3):
            if model not in model_index or audio not in test_index:
                raise ValueError(
                    f"Unknown CN-Celeb1 trial reference in {path}: {model} {audio}"
                )
            i, j = model_index[model], test_index[audio]
            if target[i, j] or nontarget[i, j]:
                raise ValueError(
                    f"Duplicate CN-Celeb1 trial in {path}: {model} {audio}"
                )
            if label == "1":
                target[i, j] = True
            elif label == "0":
                nontarget[i, j] = True
            else:
                raise ValueError(f"Invalid CN-Celeb1 trial label in {path}: {label!r}")
        if not (target.any() or nontarget.any()):
            raise ValueError(f"No CN-Celeb1 trials in {path}")
        return TrialKey(models, list(tests.values()), target, nontarget)

    def _prepare_eval(self) -> None:
        """Save one side of the official CN-Celeb1 evaluation protocol."""
        root = self.corpus_dir.absolute() / "eval"
        lists = root / "lists"
        enroll = self._enrollment_spec(lists)
        enrollments, trials, rows = {}, {}, []
        if self.partition == "enrollment":
            metadata = self._enrollment_metadata(lists / "enroll.map", enroll)
            pairs = []
            for model, path in enroll.items():
                speaker = model.split("-", 1)[0]
                segment_id = f"{_CORPUS_ID}-{model}"
                pairs.append((model, segment_id))
                rows.append(
                    (
                        segment_id,
                        f"{_CORPUS_ID}-{speaker}",
                        *metadata[model],
                        str(root / path),
                    )
                )
            enrollments["enrollment"] = EnrollmentMap(
                pd.DataFrame(pairs, columns=["modelid", "segmentid"])
            )
        else:
            tests = {}
            path = lists / "test.lst"
            for (audio,) in self._read_rows(path, 1):
                flac = self._released_flac(audio, "test")
                speaker, _, clip = flac.name.partition("-")
                match = _CLIP_NAME.fullmatch(clip)
                if _SPEAKER_ID.fullmatch(speaker) is None or match is None:
                    raise ValueError(
                        f"Invalid CN-Celeb1 test filename in {path}: {audio}"
                    )
                if audio in tests:
                    raise ValueError(
                        f"Duplicate CN-Celeb1 test clip in {path}: {audio}"
                    )
                genre, session, _ = match.groups()
                segment_id = f"{_CORPUS_ID}-{flac.stem}"
                tests[audio] = segment_id
                rows.append(
                    (
                        segment_id,
                        f"{_CORPUS_ID}-{speaker}",
                        genre,
                        session,
                        str(root / flac),
                    )
                )
            if not tests:
                raise ValueError(f"No CN-Celeb1 test clips in {path}")
            trials["trials"] = self._trial_key(
                lists / "trials.lst", sorted(enroll), tests
            )

        audio = pd.DataFrame(
            rows, columns=["id", "speaker", "genre", "session_id", "storage_path"]
        ).sort_values("id")
        if not audio["id"].is_unique:
            raise ValueError("Nonunique CN-Celeb1 evaluation segment IDs")
        with ThreadPoolExecutor(max_workers=self.num_threads) as pool:
            info = list(pool.map(_flac_info, map(Path, audio["storage_path"])))
        audio["sample_freq"] = [item.samplerate for item in info]
        audio["duration"] = [item.frames / item.samplerate for item in info]
        recordings = RecordingSet(
            audio[["id", "storage_path", "duration", "sample_freq"]].copy()
        )
        if self.target_sample_freq is not None:
            recordings["target_sample_freq"] = self.target_sample_freq
        segments = audio.drop(columns=["storage_path", "sample_freq"])
        segments["original_bandwidth"] = audio["sample_freq"] / 2
        segments["corpusid"] = _CORPUS_ID
        segments["dataset"] = self.dataset_name()
        segments["source_type"] = "afv"
        segments["subset"] = self.subset
        segments["partition"] = self.partition
        classes = {
            name: ClassInfo(
                pd.DataFrame({"id": sorted(segments[name].dropna().unique())})
            )
            for name in ("speaker", "genre")
            if segments[name].notna().any()
        }
        HyperDataset(
            SegmentSet(segments),
            recordings=recordings,
            classes=classes,
            enrollments=enrollments,
            trials=trials,
        ).save(self.output_dir)
        logging.info(
            "Prepared %d CN-Celeb1 eval %s recordings", len(segments), self.partition
        )

    def _prepare(self) -> None:
        """Prepare the selected official development or evaluation bundle."""
        if self.subset == "dev":
            self._prepare_training()
        else:
            self._prepare_eval()
