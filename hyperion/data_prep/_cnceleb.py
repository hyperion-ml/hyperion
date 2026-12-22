"""Shared preparation for the CN-Celeb training audio."""

import csv
import logging
import os
import re
import shlex
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import groupby, islice
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple, Optional

import pandas as pd
import soundfile as sf
from jsonargparse import ActionYesNo, ArgumentParser

from ..utils import ClassInfo, HyperDataset, PathLike
from .data_prep import DataPrep

_CORPUS_ID = "cnceleb"
_SPEAKER_ID = re.compile(r"id[0-9]+")
_CLIP_NAME = re.compile(r"([a-z_]+)-([0-9]+)-([0-9]+)\.flac")


class _Recording(NamedTuple):
    id: str
    genre: str
    session_id: str
    storage_path: str
    duration: float
    sample_freq: int


class _FlacInfo(NamedTuple):
    frames: int
    samplerate: int
    channels: int
    subtype: str


def _flac_info(path: Path) -> _FlacInfo:
    """Read and validate a CN-Celeb FLAC header.

    Args:
        path: Source audio path.

    Returns:
        Frame count, sample rate, channel count, and subtype.
    """
    try:
        info = sf.info(path)
    except (OSError, RuntimeError) as error:
        raise ValueError(f"Cannot inspect CN-Celeb FLAC: {path}") from error
    if info.frames <= 0 or info.samplerate <= 0:
        raise ValueError(f"Empty or invalid CN-Celeb FLAC: {path}")
    return _FlacInfo(info.frames, info.samplerate, info.channels, info.subtype)


class _CNCelebTraining:
    """Share training preparation between the CN-Celeb DataPrep subclasses.

    Attributes:
        speaker_list (str): Release-relative speaker list used for training.
        release_name (str): Corpus release name used in messages.
        cat_sessions (bool): Whether to concatenate clips within each session.
    """

    speaker_list: str
    release_name: str

    def __init__(
        self,
        corpus_dir: PathLike,
        output_dir: PathLike,
        cat_sessions: bool = False,
        use_kaldi_ids: bool = False,
        target_sample_freq: Optional[int] = None,
        num_threads: int = 10,
    ) -> None:
        if num_threads < 1:
            raise ValueError("num_threads must be at least 1")
        super().__init__(
            corpus_dir, output_dir, use_kaldi_ids, target_sample_freq, num_threads
        )
        self.cat_sessions = cat_sessions

    @staticmethod
    def add_class_args(parser: ArgumentParser) -> None:
        """Add the session layout option and common preparation arguments.

        Args:
            parser: Parser to extend.
        """
        DataPrep.add_class_args(parser)
        parser.add_argument(
            "--cat-sessions",
            action=ActionYesNo,
            default=False,
            help="Concatenate clips within each speaker, genre, and session.",
        )

    def _speaker_ids(self) -> list[str]:
        """Read and validate the speaker IDs in the training release."""
        path = self.corpus_dir / self.speaker_list
        speakers = path.read_text(encoding="utf-8").split()
        if not speakers or len(speakers) != len(set(speakers)):
            raise ValueError(f"Empty or duplicate CN-Celeb speaker IDs in {path}")
        for speaker in speakers:
            if _SPEAKER_ID.fullmatch(speaker) is None:
                raise ValueError(f"Invalid CN-Celeb speaker ID {speaker!r} in {path}")
        return sorted(speakers)

    @staticmethod
    def _concat_command(
        stage: Path, relative_output: Path, rec_id: str, clips: list[Path]
    ) -> str:
        """Stage an FFmpeg list and build its published playback command.

        Args:
            stage: Temporary output directory.
            relative_output: Final output directory relative to the working directory.
            rec_id: Session recording ID.
            clips: Ordered source FLACs.

        Returns:
            FFmpeg pipe for the published session.
        """
        relative_list = Path("lists_cat") / f"{rec_id}.ffconcat"
        with (stage / relative_list).open("w", encoding="utf-8") as stream:
            stream.write("ffconcat version 1.0\n")
            for clip in clips:
                path = str(clip)
                if "\r" in path or "\n" in path:
                    raise ValueError(f"Invalid path for FFmpeg concat list: {path!r}")
                path = path.replace("'", "'\\''")
                stream.write(f"file '{path}'\n")
        target = shlex.quote(str(relative_output / relative_list))
        return f"ffmpeg -v error -f concat -safe 0 -i {target} -f wav -acodec pcm_s16le - |"

    def _speaker_recordings(
        self, speaker: str, stage: Path, relative_output: Path
    ) -> list[_Recording]:
        """Read one speaker's clip headers and assemble recording rows.

        Args:
            speaker: Released speaker ID.
            stage: Temporary output directory.
            relative_output: Final output directory relative to the working directory.

        Returns:
            Recording rows for the speaker in the selected layout.
        """
        directory = self.corpus_dir.absolute() / "data" / speaker
        clips = []
        for path in directory.glob("*.flac"):
            match = _CLIP_NAME.fullmatch(path.name)
            if match is None:
                raise ValueError(f"Unexpected CN-Celeb clip filename: {path}")
            genre, session, utterance = match.groups()
            clips.append(
                (genre, session, int(utterance), utterance, path, _flac_info(path))
            )
        if not clips:
            raise ValueError(
                f"No {self.release_name} FLACs for listed speaker in {directory}"
            )
        clips.sort()
        speaker_id = f"{_CORPUS_ID}-{speaker}"
        if not self.cat_sessions:
            return [
                _Recording(
                    f"{speaker_id}-{path.stem}",
                    genre,
                    session,
                    str(path),
                    info.frames / info.samplerate,
                    info.samplerate,
                )
                for genre, session, _, _, path, info in clips
            ]

        recordings = []
        for (genre, session), members in groupby(clips, key=lambda clip: clip[:2]):
            group = list(members)
            rec_id = f"{speaker_id}-{genre}-{session}"
            paths = [clip[4] for clip in group]
            infos = [clip[5] for clip in group]
            formats = {(info.samplerate, info.channels, info.subtype) for info in infos}
            if len(formats) != 1:
                raise ValueError(f"Incompatible FLAC formats for CN-Celeb {rec_id}")
            storage_path = str(paths[0])
            if len(paths) > 1:
                storage_path = self._concat_command(
                    stage, relative_output, rec_id, paths
                )
            sample_freq = infos[0].samplerate
            duration = sum(info.frames for info in infos) / sample_freq
            recordings.append(
                _Recording(rec_id, genre, session, storage_path, duration, sample_freq)
            )
        return recordings

    def _write_manifests(self, stage: Path) -> None:
        """Write the prepared training tables in bounded speaker batches.

        Args:
            stage: Temporary output directory.
        """
        speakers = self._speaker_ids()
        segments = stage / "segments.csv"
        recordings = stage / "recordings.csv"
        if self.cat_sessions:
            (stage / "lists_cat").mkdir()
        prepare_speaker = partial(
            self._speaker_recordings,
            stage=stage,
            relative_output=Path(os.path.relpath(self.output_dir)),
        )
        genres = set()
        count = 0
        dataset = self.dataset_name()
        target_rate = (
            () if self.target_sample_freq is None else (self.target_sample_freq,)
        )
        with (
            segments.open("w", encoding="utf-8", newline="") as seg_stream,
            recordings.open("w", encoding="utf-8", newline="") as rec_stream,
            ThreadPoolExecutor(max_workers=self.num_threads) as pool,
        ):
            seg_writer = csv.writer(seg_stream)
            rec_writer = csv.writer(rec_stream)
            seg_writer.writerow(
                (
                    "id",
                    "speaker",
                    "genre",
                    "session_id",
                    "duration",
                    "original_bandwidth",
                    "corpusid",
                    "dataset",
                    "source_type",
                )
            )
            rec_header = ("id", "storage_path", "duration", "sample_freq")
            rec_writer.writerow(
                (*rec_header, "target_sample_freq") if target_rate else rec_header
            )
            source = iter(speakers)
            while batch := list(islice(source, 32)):
                for speaker, rows in zip(batch, pool.map(prepare_speaker, batch)):
                    speaker_id = f"{_CORPUS_ID}-{speaker}"
                    count += len(rows)
                    for row in rows:
                        genres.add(row.genre)
                        seg_writer.writerow(
                            (
                                row.id,
                                speaker_id,
                                row.genre,
                                row.session_id,
                                row.duration,
                                row.sample_freq / 2,
                                _CORPUS_ID,
                                dataset,
                                "afv",
                            )
                        )
                        rec_writer.writerow(
                            (
                                row.id,
                                row.storage_path,
                                row.duration,
                                row.sample_freq,
                                *target_rate,
                            )
                        )

        classes = {
            "speaker": ClassInfo(
                pd.DataFrame({"id": [f"{_CORPUS_ID}-{s}" for s in speakers]})
            ),
            "genre": ClassInfo(pd.DataFrame({"id": sorted(genres)})),
        }
        HyperDataset(segments, recordings=recordings, classes=classes).save(stage)
        logging.info(
            "Prepared %d %s recordings from %d speakers",
            count,
            self.release_name,
            len(speakers),
        )

    def _prepare_training(self) -> None:
        """Stage and publish the training bundle."""
        with TemporaryDirectory(
            prefix=f".{self.dataset_name()}-", dir=self.output_dir.absolute()
        ) as tmp:
            stage = Path(tmp)
            self._write_manifests(stage)
            lists = stage / "lists_cat"
            if lists.exists():
                destination = self.output_dir / lists.name
                previous = stage / "previous_lists_cat"
                if destination.exists():
                    destination.rename(previous)
                try:
                    lists.rename(destination)
                except OSError:
                    if previous.exists():
                        previous.rename(destination)
                    raise
            for table in stage.glob("*.csv"):
                table.replace(self.output_dir / table.name)
            (stage / "dataset.yaml").replace(self.output_dir / "dataset.yaml")
