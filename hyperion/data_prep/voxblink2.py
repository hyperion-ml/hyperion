"""Prepare locally cropped VoxBlink2 audio for speaker recognition."""

import csv
import logging
import os
import re
import shlex
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Iterator, NamedTuple, Optional

import pycountry
import soundfile as sf
from jsonargparse import ActionYesNo, ArgumentParser

from ..utils import HyperDataset, PathLike
from ..utils.langcodes import language_to_alpha3
from ._voxblink_speakers import CORPUS_ID, load_speaker_exclusions, load_speaker_map
from .data_prep import DataPrep

_SPEAKER_ID = re.compile(r"id[0-9]+")
_VIDEO_ID = re.compile(r"[A-Za-z0-9_-]+")


class _Clip(NamedTuple):
    path: Path
    frames: int
    sample_rate: int
    channels: int
    subtype: str


class _Recording(NamedTuple):
    id: str
    storage_path: str
    duration: float
    sample_rate: int
    video_id: str
    language_est: Optional[str]


@lru_cache(maxsize=256)
def _asr_language(code: str) -> Optional[str]:
    """Normalize a usable Whisper language prediction."""
    try:
        code = language_to_alpha3(code.strip().lower())
    except ValueError:
        return None
    if code in {"und", "mul", "mis", "zxx"} or not pycountry.languages.get(
        alpha_3=code
    ):
        return None
    return code


class VoxBlink2DataPrep(DataPrep):
    """Prepare VoxBlink2 as one training bundle.

    Attributes:
        corpus_dir (Path): Corpus root containing `audio` and `resource`.
        output_dir (Path): Destination for prepared manifests and concat lists.
        use_kaldi_ids (bool): Shared flag. IDs always start with the speaker ID.
        target_sample_freq (Optional[int]): Optional downstream resampling rate.
        num_threads (int): Workers for speaker directories and WAV headers.
        cat_videos (bool): Whether to concatenate cuts within a speaker and video.
        merge_duplicated_speakers (bool): Whether to use confirmed canonical speaker labels.
        remove_vb1_speakers (bool): Whether to exclude speakers linked to VoxBlink1.
    """

    def __init__(
        self,
        corpus_dir: PathLike,
        output_dir: PathLike,
        cat_videos: bool = False,
        use_kaldi_ids: bool = False,
        target_sample_freq: Optional[int] = None,
        num_threads: int = 10,
        merge_duplicated_speakers: bool = False,
        remove_vb1_speakers: bool = False,
    ) -> None:
        if num_threads < 1:
            raise ValueError("num_threads must be at least 1")
        super().__init__(
            corpus_dir, output_dir, use_kaldi_ids, target_sample_freq, num_threads
        )
        self.cat_videos = cat_videos
        self.merge_duplicated_speakers = merge_duplicated_speakers
        self.remove_vb1_speakers = remove_vb1_speakers

    @staticmethod
    def dataset_name() -> str:
        """Return the registered CLI name."""
        return "voxblink2"

    @staticmethod
    def add_class_args(parser: ArgumentParser) -> None:
        """Add shared preparation options and the video layout flag.

        Args:
            parser: Parser to extend.
        """
        DataPrep.add_class_args(parser)
        parser.add_argument(
            "--cat-videos",
            action=ActionYesNo,
            default=False,
            help="Concatenate cuts from each speaker and video.",
        )
        parser.add_argument(
            "--merge-duplicated-speakers",
            action=ActionYesNo,
            default=False,
            help="Use canonical speaker labels from resource/vb2_confirmed_speaker_map.csv.",
        )
        parser.add_argument(
            "--remove-vb1-speakers",
            action=ActionYesNo,
            default=False,
            help="Exclude speakers listed in resource/vb2_exclude_vb1_overlap.txt.",
        )

    def _speaker_videos(self) -> Iterator[tuple[str, list[str]]]:
        """Yield sorted speakers and their released video IDs."""
        path = self.corpus_dir / "resource" / "data" / "spk2videos"
        with path.open(encoding="utf-8") as stream:
            listed_speakers = sorted(line.strip() for line in stream if line.strip())
        previous = None
        for line in listed_speakers:
            speaker, *videos = line.split()
            if (
                not _SPEAKER_ID.fullmatch(speaker)
                or not videos
                or any(not _VIDEO_ID.fullmatch(video) for video in videos)
            ):
                raise ValueError(
                    f"Invalid VoxBlink2 speaker/video row in {path}: {line!r}"
                )
            if speaker == previous or len(videos) != len(set(videos)):
                raise ValueError(
                    f"Duplicate VoxBlink2 speaker or video in {path}: {speaker}"
                )
            previous = speaker
            yield speaker, sorted(videos)

    def _read_asr_languages(self, speaker: str) -> dict[str, Optional[str]]:
        """Read one language prediction per utterance for a speaker.

        Args:
            speaker: Original VoxBlink2 speaker ID.

        Returns:
            Normalized predictions keyed by original utterance ID.
        """
        path = self.corpus_dir / "resource" / "asr_res" / speaker
        labels = {}
        try:
            stream = path.open(encoding="utf-8", errors="replace")
        except FileNotFoundError:
            return labels
        with stream:
            for line in stream:
                fields = line.split("\t", maxsplit=2)
                if len(fields) < 2 or not fields[0].startswith(f"{speaker}-"):
                    continue
                utterance, code = fields[:2]
                language = _asr_language(code)
                if language is not None:
                    # Conflicting copies of a prediction cannot cast a vote.
                    labels[utterance] = (
                        language
                        if labels.get(utterance, language) == language
                        else None
                    )
        return labels

    @staticmethod
    def _video_clips(directory: Path) -> list[_Clip]:
        """Read WAV headers in numeric utterance order from a video directory.

        Args:
            directory: Location of the cropped WAVs for one video.

        Returns:
            Ordered clips, or an empty list for a missing or empty directory.
        """
        try:
            with os.scandir(directory) as entries:
                paths = [
                    Path(entry.path)
                    for entry in entries
                    if entry.name.lower().endswith(".wav") and entry.is_file()
                ]
        except FileNotFoundError:
            return []
        if any(not re.fullmatch(r"[0-9]+", path.stem) for path in paths):
            raise ValueError(
                f"Expected numeric VoxBlink2 utterance names in {directory}"
            )
        paths.sort(key=lambda path: (int(path.stem), path.stem))
        if len({path.stem for path in paths}) != len(paths):
            raise ValueError(f"Duplicate VoxBlink2 utterance names in {directory}")
        clips = []
        for path in paths:
            try:
                info = sf.info(path)
            except (RuntimeError, OSError) as error:
                raise ValueError(f"Could not inspect VoxBlink2 WAV {path}") from error
            if info.frames <= 0 or info.samplerate <= 0:
                raise ValueError(f"Empty or invalid VoxBlink2 WAV {path}")
            clips.append(
                _Clip(path, info.frames, info.samplerate, info.channels, info.subtype)
            )
        return clips

    def _concat_path(
        self, stage: Path, speaker: str, video: str, clips: list[_Clip]
    ) -> str:
        """Write a staged FFmpeg list and return the final playback command.

        Args:
            stage: Temporary output directory.
            speaker: Prefixed speaker ID used in the output.
            video: Original YouTube video ID.
            clips: Ordered input WAVs.

        Returns:
            A WAV pipe command referencing the published concat list.
        """
        formats = {(clip.sample_rate, clip.channels, clip.subtype) for clip in clips}
        if len(formats) != 1:
            raise ValueError(
                f"Incompatible WAV formats for VoxBlink2 video {speaker}/{video}"
            )
        relative_path = Path("lists_cat") / speaker / f"{video}.ffconcat"
        list_path = stage / relative_path
        list_path.parent.mkdir(parents=True, exist_ok=True)
        with list_path.open("w", encoding="utf-8") as stream:
            stream.write("ffconcat version 1.0\n")
            for clip in clips:
                path = str(clip.path)
                if "\r" in path or "\n" in path:
                    raise ValueError(f"Invalid path for FFmpeg concat list: {path!r}")
                path = path.replace("'", "'\\''")
                stream.write(f"file '{path}'\n")
        target = shlex.quote(str(self.output_dir.absolute() / relative_path))
        return f"ffmpeg -v error -f concat -safe 0 -i {target} -f wav -acodec pcm_s16le - |"

    def _prepare_speaker(
        self, speaker_videos: tuple[str, list[str]], stage: Path
    ) -> tuple[str, list[_Recording], list[str]]:
        """Build manifest rows and collect missing videos for one speaker.

        Args:
            speaker_videos: Original speaker ID and their released video IDs.
            stage: Temporary output directory for concat lists.

        Returns:
            Prefixed speaker ID, recording rows, and missing video IDs.
        """
        speaker, videos = speaker_videos
        speaker_id = f"{CORPUS_ID}-{speaker}"
        audio_dir = self.corpus_dir.absolute() / "audio" / speaker
        asr = self._read_asr_languages(speaker)
        recordings = []
        missing = []
        for video in videos:
            clips = self._video_clips(audio_dir / video)
            if not clips:
                missing.append(f"{speaker}/{video}")
                continue
            votes = Counter(
                label
                for clip in clips
                if (label := asr.get(f"{speaker}-{video}-{clip.path.stem}"))
            )
            language = None
            if votes:
                top_language, count = votes.most_common(1)[0]
                if count * 2 > sum(votes.values()):
                    language = top_language

            video_key = f"{speaker_id}-{video}"
            if self.cat_videos:
                storage = (
                    self._concat_path(stage, speaker_id, video, clips)
                    if len(clips) > 1
                    else str(clips[0].path)
                )
                rate = clips[0].sample_rate
                duration = sum(clip.frames for clip in clips) / rate
                recordings.append(
                    _Recording(video_key, storage, duration, rate, video, language)
                )
            else:
                for clip in clips:
                    recordings.append(
                        _Recording(
                            f"{video_key}-{clip.path.stem}",
                            str(clip.path),
                            clip.frames / clip.sample_rate,
                            clip.sample_rate,
                            video,
                            language,
                        )
                    )
        return speaker_id, recordings, missing

    def _write_manifests(self, stage: Path) -> None:
        """Write a complete staged bundle in bounded batches.

        Args:
            stage: Temporary directory for the dataset and concat lists.
        """
        dataset = self.dataset_name()
        resources = self.corpus_dir / "resource"
        speaker_map = {}
        if self.merge_duplicated_speakers:
            speaker_map = load_speaker_map(resources / "vb2_confirmed_speaker_map.csv")
        excluded = set()
        if self.remove_vb1_speakers:
            ids = load_speaker_exclusions(resources / "vb2_exclude_vb1_overlap.txt")
            excluded = {speaker_map.get(speaker, speaker) for speaker in ids}
            excluded.update(
                alias
                for alias, canonical in speaker_map.items()
                if canonical in excluded
            )

        segments = stage / "segments.csv"
        recordings = stage / "recordings.csv"
        speakers = stage / "speaker.csv"
        languages = set()
        speaker_ids = set()
        missing_count = recording_count = speaker_count = 0
        missing_examples = []
        with (
            segments.open("w", encoding="utf-8", newline="") as seg_stream,
            recordings.open("w", encoding="utf-8", newline="") as rec_stream,
            speakers.open("w", encoding="utf-8", newline="") as spk_stream,
            ThreadPoolExecutor(max_workers=self.num_threads) as pool,
        ):
            seg_writer, rec_writer, spk_writer = map(
                csv.writer, (seg_stream, rec_stream, spk_stream)
            )
            seg_writer.writerow(
                (
                    "id",
                    "speaker",
                    "video_id",
                    "duration",
                    "original_bandwidth",
                    "corpusid",
                    "dataset",
                    "source_type",
                    "language_est",
                )
            )
            target_rate = (
                () if self.target_sample_freq is None else (self.target_sample_freq,)
            )
            rec_header = ("id", "storage_path", "duration", "sample_freq")
            rec_writer.writerow(
                (*rec_header, "target_sample_freq") if target_rate else rec_header
            )
            spk_writer.writerow(("id",))
            source = (
                (speaker, videos)
                for speaker, videos in self._speaker_videos()
                if f"{CORPUS_ID}-{speaker}" not in excluded
            )
            while batch := list(islice(source, 128)):
                for speaker, rows, missing in pool.map(
                    lambda item: self._prepare_speaker(item, stage), batch
                ):
                    missing_count += len(missing)
                    missing_examples.extend(missing[: 5 - len(missing_examples)])
                    if not rows:
                        continue
                    speaker_count += 1
                    recording_count += len(rows)
                    speaker = speaker_map.get(speaker, speaker)
                    speaker_ids.add(speaker)
                    for item in rows:
                        seg_writer.writerow(
                            (
                                item.id,
                                speaker,
                                item.video_id,
                                item.duration,
                                item.sample_rate / 2,
                                CORPUS_ID,
                                dataset,
                                "afv",
                                item.language_est,
                            )
                        )
                        rec_writer.writerow(
                            (
                                item.id,
                                item.storage_path,
                                item.duration,
                                item.sample_rate,
                                *target_rate,
                            )
                        )
                        if item.language_est is not None:
                            languages.add(item.language_est)
                    if speaker_count % 10000 == 0:
                        logging.info("Prepared %d VoxBlink2 speakers", speaker_count)
            spk_writer.writerows((speaker,) for speaker in sorted(speaker_ids))

        if missing_count:
            logging.warning(
                "Missing or empty audio for %d listed VoxBlink2 videos. Examples: %s",
                missing_count,
                ", ".join(missing_examples),
            )
        if not recording_count:
            raise ValueError(
                f"No usable VoxBlink2 WAVs found under {self.corpus_dir / 'audio'}"
            )

        classes = {"speaker": speakers}
        if languages:
            language_table = stage / "language_est.csv"
            with language_table.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("id",))
                writer.writerows((code,) for code in sorted(languages))
            classes["language_est"] = language_table

        # The tables are already written at their manifest paths. Save the
        # dataset lazily so the large tables stay on disk.
        HyperDataset(segments, recordings=recordings, classes=classes).save(stage)
        logging.info(
            "Prepared %d VoxBlink2 recordings from %d speakers",
            recording_count,
            len(speaker_ids),
        )

    def _prepare(self) -> None:
        """Prepare and publish the training bundle."""
        with TemporaryDirectory(
            prefix=".voxblink2-", dir=self.output_dir.absolute()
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
