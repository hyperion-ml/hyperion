"""Prepare the original VoxBlink corpus for speaker recognition."""

import logging
import re
import shlex
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import groupby, islice
from operator import attrgetter
from pathlib import Path
from typing import Callable, Iterator, Optional

import pandas as pd
import pycountry
import soundfile as sf
from jsonargparse import ActionYesNo, ArgumentParser

from ..utils import (
    ClassInfo,
    EnrollmentMap,
    HyperDataset,
    PathLike,
    ProbeKey,
    RecordingSet,
    SegmentSet,
)
from ..utils.langcodes import language_to_alpha3
from ._voxblink_speakers import CORPUS_ID, load_speaker_map
from .data_prep import DataPrep

_UTTERANCE_ID = re.compile(r"(id[0-9]+)-([A-Za-z0-9_-]+)-([0-9]+)")
_Clip = tuple[str, str, str]
_AudioInfo = tuple[str, int, int, int, str]
_OSSI_SIZES = {"small": "Small_120", "medium": "Medium_1.2k", "large": "Large_12k"}


@lru_cache(maxsize=1)
def _country_codes() -> dict[str, str]:
    """Map the release's compact location names to ISO 3166-1 alpha-3."""
    codes = {}
    for country in pycountry.countries:
        for attribute in ("name", "official_name", "common_name", "alpha_2", "alpha_3"):
            name = getattr(country, attribute, "")
            key = "".join(char for char in name.casefold() if char.isalnum())
            if key:
                codes[key] = country.alpha_3.lower()
    codes.update(
        {
            "côtedivoire": "civ",
            "russia": "rus",
            "salvador": "slv",
            "southkorea": "kor",
            "thedominicanrepublic": "dom",
            "turkey": "tur",
            "uae": "are",
            "uk": "gbr",
            "unitedstatesvirginislands": "vir",
        }
    )
    return codes


def _country_to_alpha3(value: str) -> Optional[str]:
    """Normalize a reported country without inferring a dialect."""
    key = "".join(char for char in value.casefold() if char.isalnum())
    return _country_codes().get(key)


class VoxBlink1DataPrep(DataPrep):
    """Prepare VoxBlink-clean or full VoxBlink with optional OSSI protocols.

    Attributes:
        corpus_dir (Path): VoxBlink root containing `audio` and `resource`.
        output_dir (Path): Destination for the saved HyperDataset bundle.
        use_kaldi_ids (bool): Shared flag. IDs always start with the speaker ID.
        target_sample_freq (Optional[int]): Optional downstream resampling rate.
        num_threads (int): Workers used to inspect WAV headers.
        subset (str): Released utterance list, either `clean` or `full`.
        cat_videos (bool): Whether to concatenate the selected clips per video.
        merge_duplicated_speakers (bool): Whether to use confirmed canonical speaker labels.
    """

    def __init__(
        self,
        corpus_dir: PathLike,
        output_dir: PathLike,
        subset: str = "clean",
        cat_videos: bool = False,
        use_kaldi_ids: bool = False,
        target_sample_freq: Optional[int] = None,
        num_threads: int = 10,
        merge_duplicated_speakers: bool = False,
    ) -> None:
        if subset not in ("clean", "full"):
            raise ValueError(f"VoxBlink1 subset must be clean or full, got {subset!r}")
        if num_threads < 1:
            raise ValueError("num_threads must be at least 1")
        super().__init__(
            corpus_dir, output_dir, use_kaldi_ids, target_sample_freq, num_threads
        )
        self.subset = subset
        self.cat_videos = cat_videos
        self.merge_duplicated_speakers = merge_duplicated_speakers

    @staticmethod
    def dataset_name() -> str:
        """Return the registered CLI dataset name."""
        return "voxblink1"

    @staticmethod
    def add_class_args(parser: ArgumentParser) -> None:
        """Add common arguments and VoxBlink1 corpus and audio selections.

        Args:
            parser: Parser to extend.
        """
        DataPrep.add_class_args(parser)
        parser.add_argument(
            "--subset",
            choices=("clean", "full"),
            default="clean",
            help="Released utterance list to prepare.",
        )
        parser.add_argument(
            "--cat-videos",
            action=ActionYesNo,
            default=False,
            help="Concatenate the selected utterances from each speaker and video.",
        )
        parser.add_argument(
            "--merge-duplicated-speakers",
            action=ActionYesNo,
            default=False,
            help="Use canonical speaker labels from resource/vb1_confirmed_speaker_map.csv.",
        )

    def _read_utterance_list(self) -> Iterator[_Clip]:
        """Yield unique speaker, video, and utterance IDs from the selected list."""
        list_path = self.corpus_dir / "resource" / "data" / f"utt_{self.subset}.txt"
        seen = set()
        with list_path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                utterance_id = line.strip()
                if not utterance_id:
                    continue
                match = _UTTERANCE_ID.fullmatch(utterance_id)
                if match is None or utterance_id in seen:
                    raise ValueError(
                        f"Invalid or duplicate VoxBlink1 ID {utterance_id!r} "
                        f"in {list_path}:{line_number}"
                    )
                seen.add(utterance_id)
                yield match.groups()

    @staticmethod
    def _inspect_wav(path: Path) -> Optional[_AudioInfo]:
        """Read the native WAV header, returning None for missing files."""
        try:
            info = sf.info(path)
        except (OSError, RuntimeError) as exc:
            try:
                path.stat()
            except FileNotFoundError:
                return None
            raise ValueError(f"Could not inspect VoxBlink1 WAV {path}") from exc
        if info.frames <= 0 or info.samplerate <= 0:
            raise ValueError(f"Empty or invalid VoxBlink1 WAV {path}")
        return str(path), info.frames, info.samplerate, info.channels, info.subtype

    def _inspect_clips(self) -> pd.DataFrame:
        """Match the selected IDs to local WAV headers and report missing clips."""
        audio_dir = self.corpus_dir.absolute() / "audio"
        utterances = self._read_utterance_list()
        rows = []
        missing_count = 0
        missing_examples = []
        with ThreadPoolExecutor(max_workers=self.num_threads) as pool:
            while batch := list(islice(utterances, 2048)):
                paths = [audio_dir / s / v / f"{u}.wav" for s, v, u in batch]
                for clip, info in zip(batch, pool.map(self._inspect_wav, paths)):
                    if info is None:
                        missing_count += 1
                        if len(missing_examples) < 5:
                            missing_examples.append("-".join(clip))
                        continue
                    rows.append((*clip, *info))
        if missing_count:
            logging.warning(
                "Missing %d VoxBlink1 %s WAVs listed in the release. Examples: %s",
                missing_count,
                self.subset,
                ", ".join(missing_examples),
            )
        if not rows:
            raise ValueError(
                f"No usable VoxBlink1 {self.subset} WAVs found under {audio_dir}"
            )
        clips = pd.DataFrame(
            rows,
            columns=[
                "speaker",
                "video_id",
                "utterance",
                "storage_path",
                "frames",
                "sample_freq",
                "channels",
                "subtype",
            ],
        )
        clips["speaker"] = f"{CORPUS_ID}-" + clips["speaker"]
        return clips

    def _concatenate_videos(self, clips: pd.DataFrame) -> pd.DataFrame:
        """Build FFmpeg concat lists and one recording row per speaker and video."""
        list_dir = self.output_dir.absolute() / "lists_cat"
        list_dir.mkdir(exist_ok=True)
        ordered = clips.assign(utterance_order=clips["utterance"].astype(int))
        ordered.sort_values(
            ["speaker", "video_id", "utterance_order", "utterance"], inplace=True
        )
        rows = []
        for (speaker, video_id), group in groupby(
            ordered.itertuples(index=False), key=attrgetter("speaker", "video_id")
        ):
            members = list(group)
            rec_id = f"{speaker}-{video_id}"
            formats = {
                (clip.sample_freq, clip.channels, clip.subtype) for clip in members
            }
            if len(formats) != 1:
                raise ValueError(
                    f"Incompatible WAV formats for VoxBlink1 video {rec_id}"
                )
            list_path = list_dir / f"{rec_id}.ffconcat"
            with list_path.open("w", encoding="utf-8") as stream:
                stream.write("ffconcat version 1.0\n")
                for clip in members:
                    path = clip.storage_path
                    if "\n" in path or "\r" in path:
                        raise ValueError(
                            f"Invalid path for FFmpeg concat list: {path!r}"
                        )
                    path = path.replace("'", "'\\''")
                    stream.write(f"file '{path}'\n")
            command = (
                f"ffmpeg -v error -f concat -safe 0 -i {shlex.quote(str(list_path))}"
                " -f wav -acodec pcm_s16le - |"
            )
            rows.append(
                (
                    rec_id,
                    speaker,
                    video_id,
                    command,
                    sum(clip.frames for clip in members),
                    members[0].sample_freq,
                )
            )
        return pd.DataFrame(
            rows,
            columns=[
                "id",
                "speaker",
                "video_id",
                "storage_path",
                "frames",
                "sample_freq",
            ],
        )

    def _read_speaker_labels(
        self, filename: str, normalize: Callable[[str], Optional[str]]
    ) -> dict[str, str]:
        """Load an optional speaker map, omitting unknown and conflicting labels."""
        path = self.corpus_dir / "resource" / "meta" / filename
        if not path.is_file():
            return {}
        normalize_value = lru_cache(maxsize=None)(normalize)
        labels = defaultdict(set)
        unmapped = set()
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                fields = line.split(maxsplit=1)
                if not fields:
                    continue
                if len(fields) != 2:
                    logging.warning(
                        "Skipping incomplete VoxBlink1 metadata at %s:%d",
                        path,
                        line_number,
                    )
                    continue
                speaker, raw_value = fields
                value = raw_value.strip()
                try:
                    normalized = normalize_value(value)
                except ValueError:
                    normalized = None
                if normalized is None:
                    unmapped.add(value)
                labels[f"{CORPUS_ID}-{speaker}"].add(normalized)

        if unmapped:
            logging.warning(
                "Unmapped VoxBlink1 %s values: %s", filename, sorted(unmapped)
            )
        conflicts = sorted(
            speaker for speaker, values in labels.items() if len(values) > 1
        )
        if conflicts:
            logging.warning(
                "Conflicting VoxBlink1 %s labels for %s", filename, conflicts
            )
        return {
            speaker: value
            for speaker, values in labels.items()
            if len(values) == 1
            for value in values
            if value is not None
        }

    def _read_ossi_list(self, path: Path, speakers: pd.Series) -> pd.DataFrame:
        """Read a gallery or probe list and resolve it against prepared segments.

        Args:
            path: Released OSSI list with utterance IDs and integer labels.
            speakers: Prefixed speaker IDs indexed by prepared segment ID.

        Returns:
            The protocol rows with resolved segment and speaker IDs.
        """
        try:
            rows = pd.read_csv(path, sep=r"\s+", header=None, dtype="string")
        except (pd.errors.ParserError, pd.errors.EmptyDataError) as error:
            raise ValueError(f"Invalid VoxBlink1 OSSI list {path}: {error}") from error
        if rows.shape[1] != 2 or not rows[1].str.fullmatch(r"[0-9]+", na=False).all():
            raise ValueError(f"Expected utterance IDs and integer labels in {path}")
        rows.columns = ["segmentid", "label"]
        rows["segmentid"] = f"{CORPUS_ID}-" + rows["segmentid"]
        rows["label"] = rows["label"].astype(int)
        duplicates = rows["segmentid"].duplicated()
        if duplicates.any():
            examples = rows.loc[duplicates, "segmentid"].head().tolist()
            raise ValueError(
                f"Duplicate segment IDs in VoxBlink1 OSSI {path}: {examples}"
            )
        rows["speaker"] = rows["segmentid"].map(speakers)
        missing = rows["speaker"].isna()
        if missing.any():
            examples = rows.loc[missing, "segmentid"].head().tolist()
            raise ValueError(
                f"{path} references {missing.sum()} unavailable VoxBlink1 OSSI "
                f"segments. Examples: {examples}"
            )
        return rows

    def _make_ossi_protocols(
        self, ossi_dir: Path, segments: pd.DataFrame
    ) -> tuple[dict[str, EnrollmentMap], dict[str, ProbeKey]]:
        """Build the nine released OSSI gallery and probe pairs.

        Args:
            ossi_dir: Directory containing the small, medium, and large protocols.
            segments: Prepared utterance metadata with prefixed IDs.

        Returns:
            The enrollment maps and matching probe keys by manifest name.
        """
        speakers = segments["speaker"].set_axis(segments["id"])
        enrollments = {}
        probes = {}
        for size, folder in _OSSI_SIZES.items():
            for per_speaker in (1, 3, 5):
                condition = f"perspk{per_speaker}"
                directory = ossi_dir / folder / condition
                gallery = self._read_ossi_list(directory / "gallery", speakers)
                models = gallery[["label", "speaker"]].drop_duplicates()
                if (
                    set(models["label"]) != set(range(len(models)))
                    or not models["speaker"].is_unique
                    or not gallery["label"].value_counts().eq(per_speaker).all()
                ):
                    raise ValueError(
                        f"Inconsistent VoxBlink1 OSSI gallery in {directory}"
                    )
                speaker_by_label = models.set_index("label")["speaker"]

                probe = self._read_ossi_list(directory / "probe", speakers)
                if probe["segmentid"].isin(gallery["segmentid"]).any():
                    raise ValueError(f"Overlapping gallery and probe in {directory}")
                # The release uses the number of gallery models as the unknown label.
                unknown = probe["label"].eq(len(speaker_by_label))
                gallery_speaker = probe["label"].map(speaker_by_label)
                wrong_speaker = gallery_speaker.ne(probe["speaker"]).fillna(True)
                enrolled = probe["speaker"].isin(speaker_by_label)
                invalid = (unknown & enrolled) | (~unknown & wrong_speaker)
                if invalid.any():
                    examples = probe.loc[invalid, "segmentid"].head().tolist()
                    raise ValueError(
                        f"Inconsistent VoxBlink1 OSSI probe labels in {directory}. "
                        f"Examples: {examples}"
                    )

                model_ids = {
                    label: f"{folder}-{condition}-{label}"
                    for label in speaker_by_label.index
                }
                gallery["modelid"] = gallery["label"].map(model_ids)
                probe["modelid"] = probe["label"].map(model_ids)
                suffix = f"ossi_{size}_{condition}"
                enrollments[f"gallery_{suffix}"] = EnrollmentMap(
                    gallery[["modelid", "segmentid"]].copy()
                )
                probes[f"probes_{suffix}"] = ProbeKey(probe[["modelid", "segmentid"]])
        return enrollments, probes

    def _prepare(self) -> None:
        """Save the selected VoxBlink1 audio, segments, and speaker classes."""
        speaker_map = {}
        if self.merge_duplicated_speakers:
            speaker_map = load_speaker_map(
                self.corpus_dir / "resource" / "vb1_confirmed_speaker_map.csv"
            )
        logging.info(
            "Reading VoxBlink1 %s WAV headers in %s", self.subset, self.corpus_dir
        )
        clips = self._inspect_clips()
        if self.cat_videos:
            audio = self._concatenate_videos(clips)
        else:
            audio = clips.assign(
                id=clips["speaker"] + "-" + clips["video_id"] + "-" + clips["utterance"]
            )
        audio["duration"] = audio["frames"] / audio["sample_freq"]
        audio.sort_values("id", inplace=True)
        recordings = RecordingSet(
            audio[["id", "storage_path", "duration", "sample_freq"]].copy()
        )
        if self.target_sample_freq is not None:
            recordings["target_sample_freq"] = self.target_sample_freq

        gender_codes = {"male": "m", "female": "f"}
        speaker_labels = {
            "gender": self._read_speaker_labels(
                "spk2gender", lambda value: gender_codes.get(value.lower())
            ),
            # The final field is the full-release clip count for this speaker.
            "language_est": self._read_speaker_labels(
                "spk2lan", lambda value: language_to_alpha3(value.rsplit(maxsplit=1)[0])
            ),
            "speaker_country": self._read_speaker_labels("spk2loc", _country_to_alpha3),
        }
        segments = audio[["id", "speaker", "video_id", "duration"]].copy()
        segments["original_bandwidth"] = audio["sample_freq"] / 2
        segments["corpusid"] = CORPUS_ID
        segments["dataset"] = self.dataset_name()
        segments["source_type"] = "afv"
        classes = {}
        for column in ("gender", "language_est"):
            values = segments["speaker"].map(speaker_labels[column])
            labels = sorted(values.dropna().unique())
            if labels:
                segments[column] = values
                classes[column] = ClassInfo(pd.DataFrame({"id": labels}))

        enrollments = probes = None
        ossi_dir = self.corpus_dir / "resource" / "data" / "ossi"
        if self.subset == "clean" and not self.cat_videos and ossi_dir.exists():
            logging.info("Loading VoxBlink1 OSSI protocols from %s", ossi_dir)
            enrollments, probes = self._make_ossi_protocols(ossi_dir, segments)

        if speaker_map:
            source_speakers = segments["speaker"]
            segments["speaker"] = source_speakers.map(speaker_map).fillna(
                source_speakers
            )
        speakers = pd.DataFrame({"id": sorted(segments["speaker"].unique())})
        for column, labels in speaker_labels.items():
            speakers[column] = speakers["id"].map(labels)
        speakers.dropna(axis=1, how="all", inplace=True)
        classes["speaker"] = ClassInfo(speakers)

        HyperDataset(
            segments=SegmentSet(segments),
            recordings=recordings,
            classes=classes,
            enrollments=enrollments,
            probes=probes,
        ).save(self.output_dir)
        logging.info(
            "Prepared %d VoxBlink1 %s recordings from %d clips and %d speakers",
            len(recordings),
            self.subset,
            len(clips),
            len(speakers),
        )
