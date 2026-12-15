"""Prepare the SpoofCeleb speech spoofing corpus."""

import logging
import shlex
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from jsonargparse import ActionYesNo, ArgumentParser

from ..utils import ClassInfo, EnrollmentMap, HyperDataset, RecordingSet, SegmentSet
from ..utils.misc import PathLike
from .data_prep import DataPrep
from .spoof_components import add_component_usage

spoofceleb_acoustic_system_dict = {
    "a00": None,
    "a01": "VITS",
    "a02": "MQTTS",
    "a03": "VALL-E",
    "a04": "Delay",
    "a05": "Grad-TTS",
    "a06": "Grad-TTS",
    "a07": "Grad-TTS",
    "a08": "MatchaTTS",
    "a09": "MatchaTTS",
    "a10": "MatchaTTS",
    "a11": "MQTTS",
    "a12": "Delay",
    "a13": "Grad-TTS",
    "a14": "MatchaTTS",
    "a15": "MQTTS",
    "a16": "VALL-E",
    "a17": "Grad-TTS",
    "a18": "MatchaTTS",
    "a19": "Multi-scale Transformer",
    "a20": "Multi-scale Transformer",
    "a21": "TransformerTTS",
    "a22": "BVAE-TTS",
    "a23": "BVAE-TTS",
}

spoofceleb_vocoder_dict = {
    "a00": None,
    "a01": None,
    "a02": None,
    "a03": None,
    "a04": None,
    "a05": "DiffWave",
    "a06": "BigVGAN",
    "a07": "WaveGlow",
    "a08": "DiffWave",
    "a09": "BigVGAN",
    "a10": "WaveGlow",
    "a11": None,
    "a12": None,
    "a13": "NSF-HiFiGAN",
    "a14": "HiFi-GAN",
    "a15": None,
    "a16": None,
    "a17": "HiFi-GAN",
    "a18": "NSF-HiFiGAN",
    "a19": None,
    "a20": None,
    "a21": "ParallelWaveGAN",
    "a22": "HiFi-GAN",
    "a23": "NSF-HiFiGAN",
}


class SpoofCelebDataPrep(DataPrep):
    """Prepare SpoofCeleb segments, provenance, and official evaluation trials.

    Attributes:
        corpus_dir (Path): SpoofCeleb root directory.
        subset (str): ``train``, ``dev``, or ``eval``.
        cat_videos (bool): Concatenate training clips by video and attack.
        output_dir (Path): Output HyperDataset directory.
        use_kaldi_ids (bool): Place speaker before attack in generated IDs.
        target_sample_freq (Optional[int]): Desired reader resampling rate.
        num_threads (int): Workers used to inspect recording audio.
    """

    _SOURCE_SUBSETS = {"train": "train", "dev": "development", "eval": "evaluation"}

    def __init__(
        self,
        corpus_dir: PathLike,
        subset: str,
        output_dir: PathLike,
        cat_videos: bool = False,
        use_kaldi_ids: bool = False,
        target_sample_freq: Optional[int] = None,
        num_threads: int = 10,
    ) -> None:
        super().__init__(
            corpus_dir, output_dir, use_kaldi_ids, target_sample_freq, num_threads
        )
        if subset not in self._SOURCE_SUBSETS:
            raise ValueError("subset must be one of: train, dev, eval")
        if cat_videos and subset != "train":
            raise ValueError("--cat-videos is only supported for subset=train")
        if num_threads < 1:
            raise ValueError("num_threads must be at least 1")
        self.subset = subset
        self.cat_videos = cat_videos

    @staticmethod
    def dataset_name() -> str:
        """Return the registered CLI name."""
        return "spoofceleb"

    @staticmethod
    def add_class_args(parser: ArgumentParser) -> None:
        """Add command-line options for SpoofCeleb preparation.

        Args:
            parser: Parser to extend.
        """
        DataPrep.add_class_args(parser)
        parser.add_argument("--subset", choices=["train", "dev", "eval"], required=True)
        parser.add_argument(
            "--cat-videos",
            default=False,
            action=ActionYesNo,
            help="Concatenate train clips by speaker, video, and attack system.",
        )

    def _read_metadata(self) -> pd.DataFrame:
        """Read metadata and validate source paths and IDs."""
        source_subset = self._SOURCE_SUBSETS[self.subset]
        path = self.corpus_dir / "metadata" / f"{source_subset}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"SpoofCeleb metadata not found: {path}")
        df = pd.read_csv(path, dtype=str)
        required = {"file", "speaker", "attack"}
        if not required.issubset(df.columns):
            raise ValueError(f"{path} must contain columns {sorted(required)}")
        if df.empty:
            raise ValueError(f"SpoofCeleb metadata is empty: {path}")
        if df[list(required)].isna().any().any():
            bad = df.loc[df[list(required)].isna().any(axis=1)].head(5)
            raise ValueError(f"Missing required SpoofCeleb metadata values:\n{bad}")
        df["file"] = df["file"].str.strip()
        if df["file"].duplicated().any():
            bad = df.loc[df["file"].duplicated(keep=False), "file"].head(5).tolist()
            raise ValueError(f"Duplicate SpoofCeleb metadata paths: {bad}")

        parsed = df["file"].str.extract(
            r"^(?P<attack>a\d{2})/(?P<speaker>[^/]+)/(?P<stem>(?P<video>[A-Za-z0-9_-]{11})-(?P<utterance>\d{5})-(?P<subsegment>\d{3}))\.flac$"
        )
        malformed = parsed.isna().any(axis=1)
        if malformed.any():
            raise ValueError(
                "Unexpected SpoofCeleb filename format; expected "
                "<attack>/<speaker>/<11-char-video>-<utterance>-<subsegment>.flac; "
                f"examples: {df.loc[malformed, 'file'].head(5).tolist()}"
            )
        for column in ("attack", "speaker"):
            mismatch = df[column].to_numpy() != parsed[column].to_numpy()
            if mismatch.any():
                raise ValueError(
                    f"Metadata {column} disagrees with path for "
                    f"{df.loc[mismatch, 'file'].head(5).tolist()}"
                )
        df["video_id"] = parsed["video"]
        df["voxceleb_segment_id"] = (
            df["speaker"] + "-" + df["video_id"] + "-" + parsed["utterance"]
        )
        df["source_file"] = df["file"]
        df["spoof_det"] = np.where(df["attack"] == "a00", "bonafide", "spoof")
        df["spoof_system"] = "spoofceleb-" + df["attack"]
        unknown_attacks = set(df["attack"]) - set(spoofceleb_vocoder_dict)
        if unknown_attacks:
            raise ValueError(
                f"No SpoofCeleb attack mapping for {sorted(unknown_attacks)}"
            )
        df["acoustic_system"] = df["attack"].map(spoofceleb_acoustic_system_dict)
        df["neural_codec_type"] = df["acoustic_system"].map({"VALL-E": "EnCodec"})
        df["neural_codec_resynth"] = "N"
        df["vocoder"] = df["attack"].map(spoofceleb_vocoder_dict)
        df["spoof_method"] = np.where(df["spoof_det"] == "spoof", "TTS", pd.NA)
        df["source_path"] = [
            self.corpus_dir / "flac" / source_subset / item for item in df["file"]
        ]
        missing = [str(p) for p in df["source_path"] if not p.is_file()]
        if missing:
            raise FileNotFoundError(
                f"Missing {len(missing)} audio files; examples: {missing[:5]}"
            )
        return df

    def _make_ids(self, df: pd.DataFrame) -> pd.Series:
        """Create stable corpus-prefixed IDs, honoring Kaldi speaker ordering."""
        stems = df.file.str.rsplit("/", n=1).str[-1].str.removesuffix(".flac")
        if self.use_kaldi_ids:
            values = [
                f"spoofceleb-{speaker}-{attack}-{stem}"
                for speaker, attack, stem in zip(df.speaker, df.attack, stems)
            ]
        else:
            values = [
                f"spoofceleb-{attack}-{speaker}-{stem}"
                for speaker, attack, stem in zip(df.speaker, df.attack, stems)
            ]
        ids = pd.Series(values, index=df.index, name="id")
        if ids.duplicated().any():
            raise ValueError(
                f"Generated duplicate SpoofCeleb IDs: {ids[ids.duplicated()].head().tolist()}"
            )
        return ids

    def _make_recordings_and_segments(
        self, metadata: pd.DataFrame
    ) -> Tuple[RecordingSet, SegmentSet, pd.DataFrame]:
        """Create recording and segment tables, optionally concatenating clips."""
        metadata = metadata.copy()
        metadata["source_segment_id"] = self._make_ids(metadata)
        if self.cat_videos:
            group_cols = ["speaker", "video_id", "spoof_system"]
            metadata.sort_values(group_cols + ["file"], inplace=True)
            groups = metadata.groupby(group_cols, sort=True, observed=True)
            rows: List[Dict[str, object]] = []
            membership: List[Dict[str, object]] = []
            list_dir = self.output_dir / "lists_cat"
            list_dir.mkdir(parents=True, exist_ok=True)
            for (speaker, video_id, spoof_system), group in groups:
                attack = group["attack"].iloc[0]
                rec_id = f"spoofceleb-cat-{speaker}-{video_id}-{attack}"
                list_path = list_dir / f"{rec_id}.ffconcat"
                with list_path.open("w", encoding="utf-8") as stream:
                    stream.write("ffconcat version 1.0\n")
                    for order, (_, item) in enumerate(group.iterrows(), start=1):
                        audio_path = str(item["source_path"]).replace("'", "'\\''")
                        stream.write(f"file '{audio_path}'\n")
                        membership.append(
                            {
                                "id": rec_id,
                                "source_segment_id": item["source_segment_id"],
                                "source_file": item["source_file"],
                                "voxceleb_segment_id": item["voxceleb_segment_id"],
                                "position": order,
                            }
                        )
                command = (
                    "ffmpeg -v error -f concat -safe 0 -i "
                    f"{shlex.quote(str(list_path))} -f wav -acodec pcm_s16le - |"
                )
                first = group.iloc[0]
                rows.append(
                    {
                        "id": rec_id,
                        "storage_path": command,
                        "speaker": speaker,
                        "video_id": video_id,
                        "spoof_det": first["spoof_det"],
                        "spoof_system": spoof_system,
                        "acoustic_system": first["acoustic_system"],
                        "neural_codec_type": first["neural_codec_type"],
                        "neural_codec_resynth": first["neural_codec_resynth"],
                        "vocoder": first["vocoder"],
                        "spoof_method": first["spoof_method"],
                        "voxceleb_segment_id": "",
                        "original_bandwidth": 8000,
                        "dataset": self.dataset_name(),
                        "corpusid": "voxceleb",
                        "subset": self.subset,
                    }
                )
            seg_df = pd.DataFrame(rows)
            membership_df = pd.DataFrame(membership)
            membership_df.to_csv(
                self.output_dir / "segment_membership.csv", index=False
            )
        else:
            rec_id = metadata["source_segment_id"]
            seg_df = metadata.assign(
                id=rec_id,
                dataset=self.dataset_name(),
                corpusid="voxceleb",
                subset=self.subset,
            )
            seg_df["vocoder"] = metadata["vocoder"]
            seg_df["spoof_method"] = metadata["spoof_method"]
            seg_df["original_bandwidth"] = 8000
            seg_df["storage_path"] = seg_df["source_path"].astype(str)
            membership_df = pd.DataFrame()

        if seg_df["id"].duplicated().any():
            raise ValueError("Generated duplicate recording IDs")
        rec_columns = ["id", "storage_path"]
        recordings = RecordingSet(seg_df[rec_columns].copy())
        recordings.sort()
        logging.info(
            "Reading duration and sample rate for %d recordings", len(recordings)
        )
        self.get_recording_duration(recordings)
        invalid_audio = (
            ~np.isfinite(recordings["duration"])
            | ~np.isfinite(recordings["sample_freq"])
            | (recordings["duration"] <= 0)
            | (recordings["sample_freq"] <= 0)
        )
        if invalid_audio.any():
            raise ValueError(
                "Invalid duration or sample rate for recordings: "
                f"{recordings.loc[invalid_audio, 'id'].head(5).tolist()}"
            )
        if self.target_sample_freq is not None:
            recordings["target_sample_freq"] = self.target_sample_freq
        seg_df["duration"] = seg_df["id"].map(recordings.df["duration"])
        tts = seg_df["spoof_method"].eq("TTS")
        seg_df["tts_vc_target_speaker"] = seg_df["speaker"].where(tts)
        seg_df.loc[tts, "speaker"] = pd.NA
        segments = SegmentSet(
            seg_df[
                [
                    "id",
                    "duration",
                    "speaker",
                    "tts_vc_target_speaker",
                    "video_id",
                    "voxceleb_segment_id",
                    "spoof_det",
                    "spoof_system",
                    "acoustic_system",
                    "neural_codec_type",
                    "neural_codec_resynth",
                    "spoof_method",
                    "vocoder",
                    "original_bandwidth",
                    "subset",
                    "dataset",
                    "corpusid",
                ]
            ].copy()
        )
        recordings.sort()
        segments.sort()
        return recordings, segments, membership_df

    def _make_trials(
        self, metadata: pd.DataFrame, segment_ids: Dict[str, str]
    ) -> Tuple[Dict[str, Path], Dict[str, EnrollmentMap]]:
        """Validate and write official SDD and SASV protocol tables."""
        source_subset = self._SOURCE_SUBSETS[self.subset]
        trial_paths: Dict[str, Path] = {}
        enrollment_paths: Dict[str, EnrollmentMap] = {}
        for protocol_name in ("sdd", "sasv"):
            path = (
                self.corpus_dir
                / "protocol"
                / f"{protocol_name}_{source_subset}_evaluation_protocol.csv"
            )
            if not path.is_file():
                raise FileNotFoundError(
                    f"Required SpoofCeleb protocol not found: {path}"
                )
            if protocol_name == "sdd":
                protocol = pd.read_csv(path, dtype=str)
                if list(protocol.columns) != ["file", "spoof"]:
                    raise ValueError(f"Unexpected SDD protocol columns in {path}")
                if protocol.file.duplicated().any():
                    raise ValueError(f"Duplicate files in SDD protocol: {path}")
                protocol["targettype"] = protocol["spoof"].map(
                    {"bonafide": "target", "spoof": "nontarget"}
                )
                if protocol["targettype"].isna().any():
                    raise ValueError(f"Unexpected SDD labels in {path}")
                expected = metadata.set_index("file")["spoof_det"]
                if set(protocol.file) != set(expected.index):
                    raise ValueError(
                        f"SDD protocol membership does not match {self.subset} metadata"
                    )
                expected_labels = protocol["file"].map(expected)
                if not expected_labels.equals(protocol["spoof"]):
                    bad = (
                        protocol.loc[expected_labels != protocol["spoof"], "file"]
                        .head()
                        .tolist()
                    )
                    raise ValueError(f"SDD labels disagree with metadata: {bad}")
                output = pd.DataFrame(
                    {
                        "modelid": "bonafide",
                        "segmentid": protocol["file"].map(segment_ids),
                        "targettype": protocol["targettype"],
                    }
                )
                trial_path = self.output_dir / "trials_sdd.csv"
                output.to_csv(trial_path, index=False)
                trial_paths["trials_sdd"] = trial_path
            else:
                protocol = pd.read_csv(
                    path, header=None, names=["enroll", "test", "targettype"], dtype=str
                )
                valid = {"target", "nontarget", "spoof"}
                if protocol.empty or not set(protocol.targettype).issubset(valid):
                    raise ValueError(f"Invalid SASV protocol labels in {path}")
                if protocol.duplicated(["enroll", "test"]).any():
                    raise ValueError(f"Duplicate SASV trial pairs in {path}")
                all_files = set(metadata.file)
                missing = (set(protocol.enroll) | set(protocol.test)) - all_files
                if missing:
                    raise ValueError(
                        f"SASV protocol references unknown files: {sorted(missing)[:5]}"
                    )
                enroll_parts = protocol.enroll.str.split("/")
                test_parts = protocol.test.str.split("/")
                if not enroll_parts.map(lambda parts: parts[0] == "a00").all():
                    raise ValueError(
                        "SASV enrollment audio must be bona fide a00 speech"
                    )
                same_speaker = pd.Series(
                    [
                        enroll[1] == test[1]
                        for enroll, test in zip(enroll_parts, test_parts)
                    ],
                    index=protocol.index,
                )
                bona_fide_test = test_parts.map(lambda parts: parts[0] == "a00")
                label_consistent = (
                    ((protocol.targettype == "target") & same_speaker & bona_fide_test)
                    | (
                        (protocol.targettype == "nontarget")
                        & ~same_speaker
                        & bona_fide_test
                    )
                    | ((protocol.targettype == "spoof") & ~bona_fide_test)
                )
                if not label_consistent.all():
                    bad = protocol.loc[~label_consistent].head(5)
                    raise ValueError(f"SASV labels conflict with source paths:\n{bad}")
                model_ids = {
                    item: f"spoofceleb-model-{segment_ids[item]}"
                    for item in protocol.enroll.unique()
                }
                output = pd.DataFrame(
                    {
                        "modelid": protocol.enroll.map(model_ids),
                        "segmentid": protocol.test.map(segment_ids),
                        "targettype": protocol.targettype,
                    }
                )
                trial_path = self.output_dir / "trials_sasv.csv"
                output.to_csv(trial_path, index=False)
                trial_paths["trials_sasv"] = trial_path
                enrollment_df = pd.DataFrame(
                    {
                        "modelid": list(model_ids.values()),
                        "segmentid": [segment_ids[item] for item in model_ids],
                    }
                )
                enrollment_paths["enrollment_sasv"] = EnrollmentMap(enrollment_df)
        return trial_paths, enrollment_paths

    def _prepare(self) -> None:
        """Create the requested SpoofCeleb HyperDataset bundle."""
        logging.info("Preparing SpoofCeleb %s in %s", self.subset, self.output_dir)
        metadata = self._read_metadata()
        recordings, segments, _ = self._make_recordings_and_segments(metadata)
        segment_ids = dict(zip(metadata.file, self._make_ids(metadata)))
        trials = None
        enrollments = None
        if self.subset in {"dev", "eval"}:
            trials, enrollments = self._make_trials(metadata, segment_ids)

        classes = {
            name: ClassInfo(
                pd.DataFrame({"id": sorted(segments[name].dropna().unique())})
            )
            for name in (
                "speaker",
                "spoof_det",
                "spoof_system",
                "acoustic_system",
                "spoof_method",
            )
        }
        if segments["vocoder"].notna().any():
            classes["vocoder"] = ClassInfo(
                pd.DataFrame({"id": sorted(segments["vocoder"].dropna().unique())})
            )
        if segments["neural_codec_type"].notna().any():
            classes["neural_codec_type"] = ClassInfo(
                pd.DataFrame(
                    {"id": sorted(segments["neural_codec_type"].dropna().unique())}
                )
            )
        classes["neural_codec_resynth"] = ClassInfo(pd.DataFrame({"id": ["N"]}))
        classes.update(
            add_component_usage(
                segments, known_originals=segments["spoof_det"].eq("bonafide")
            )
        )
        dataset = HyperDataset(
            segments,
            classes=classes,
            recordings=recordings,
            enrollments=enrollments,
            trials=trials,
            sparse_trials=True,
        )
        dataset.save(self.output_dir)
        logging.info(
            "Saved %d SpoofCeleb segments and %d recordings",
            len(segments),
            len(recordings),
        )
