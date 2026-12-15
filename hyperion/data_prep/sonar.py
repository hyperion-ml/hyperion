"""Data preparation for the SONAR speech and audio spoofing corpus."""

import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import quote

import numpy as np
import pandas as pd
from jsonargparse import ArgumentParser

from ..utils import ClassInfo, HyperDataset, RecordingSet, SegmentSet, TrialKey
from ..utils.misc import PathLike
from .data_prep import DataPrep
from .spoof_components import add_component_usage


class SONARDataPrep(DataPrep):
    """Prepare SONAR evaluation recordings and spoof-detection trials.

    ``eval`` includes the AudioGen environmental-sound examples. ``eval_speech``
    selects the same speech recordings without AudioGen. Both selections retain
    the source subset label ``eval`` and share stable recording identifiers.

    Attributes:
        corpus_dir (Path): Root directory containing SONAR system folders.
        output_dir (Path): Destination for the HyperDataset bundle.
        subset (str): ``eval`` or ``eval_speech`` selection.
        use_kaldi_ids (bool): Prefix IDs with known speakers when requested.
        target_sample_freq (Optional[int]): Optional downstream sample rate.
        num_threads (int): Workers used to inspect audio recordings.
    """

    _SUBSETS = ("eval", "eval_speech")
    _SYSTEMS = {
        "AudioGen": {"acoustic_system": "AudioGen"},
        "FlashSpeech": {"acoustic_system": "FlashSpeech"},
        "NaturalSpeech3": {"acoustic_system": "NaturalSpeech3"},
        "OpenAI": {"acoustic_system": "OpenAI-TTS-2024"},
        "PromptTTS2": {"acoustic_system": "PromptTTS2"},
        "VALLE": {"acoustic_system": "VALL-E"},
        "VoiceBox": {"acoustic_system": "VoiceBox"},
        "xTTS": {"acoustic_system": "XTTS-v2"},
        "real_samples": {"acoustic_system": None},
    }
    _OPENAI_VOICES = {"alloy", "echo", "fable", "onyx", "nova", "shimmer"}
    _VCTK_RE = re.compile(r"(?:^|_)p(?P<speaker>\d+)(?:_|$)", re.IGNORECASE)
    _LIBRISPEECH_RE = re.compile(
        r"^(?:librispeech_)?(?P<speaker>\d+)-\d+-\d+(?:[._-]|$)",
        re.IGNORECASE,
    )
    _LIBRITTS_RE = re.compile(r"^(?P<speaker>\d+)_\d+_\d+_\d+$")
    _XTTS_RE = re.compile(r"^(?P<speaker>\d+)_\d+$")

    def __init__(
        self,
        corpus_dir: PathLike,
        output_dir: PathLike,
        subset: str = "eval",
        use_kaldi_ids: bool = False,
        target_sample_freq: Optional[int] = None,
        num_threads: int = 10,
    ) -> None:
        """Initialize SONAR selection and shared audio options.

        Args:
            corpus_dir: SONAR corpus root.
            output_dir: Destination for the prepared HyperDataset.
            subset: Evaluation selection to prepare.
            use_kaldi_ids: Prefix IDs with known speaker identities.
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
        return "sonar"

    @staticmethod
    def add_class_args(parser: ArgumentParser) -> None:
        """Add common and SONAR-specific command-line arguments.

        Args:
            parser: Argument parser to extend.
        """
        DataPrep.add_class_args(parser)
        parser.add_argument(
            "--subset",
            choices=SONARDataPrep._SUBSETS,
            default="eval",
            help="Use all available files or exclude AudioGen environmental sounds.",
        )

    @staticmethod
    def _quote(value: str) -> str:
        """Encode a relative path component without introducing ID separators."""
        return quote(value, safe="-_.")

    @classmethod
    def _speaker_and_source(
        cls, system: str, stem: str
    ) -> Tuple[Optional[str], Optional[str]]:
        """Return only speaker/source identities supported by known file forms."""
        if system == "real_samples":
            match = cls._LIBRITTS_RE.fullmatch(stem)
            if match:
                return f"libri-{match.group('speaker')}", stem
            return None, None

        if system == "xTTS":
            match = cls._XTTS_RE.fullmatch(stem)
            if match:
                return f"libri-{match.group('speaker')}", None

        if system == "OpenAI":
            voice = stem.split("_", 1)[0].lower()
            if voice in cls._OPENAI_VOICES:
                return f"sonar-openai-{voice}", None

        if system == "VALLE":
            match = cls._VCTK_RE.search(stem)
            if match:
                return f"vctk-p{match.group('speaker')}", stem
            match = cls._LIBRISPEECH_RE.match(stem)
            if match:
                return f"libri-{match.group('speaker')}", stem

        return None, None

    def _discover(self) -> pd.DataFrame:
        """Find recognized WAVs and construct stable metadata rows.

        Returns:
            Sorted metadata for all files selected by ``self.subset``.
        """
        if not self.corpus_dir.is_dir():
            raise FileNotFoundError(
                f"SONAR corpus directory not found: {self.corpus_dir}"
            )

        rows: List[Dict[str, object]] = []
        for system, system_info in self._SYSTEMS.items():
            if self.subset == "eval_speech" and system == "AudioGen":
                continue
            system_dir = self.corpus_dir / system
            if not system_dir.is_dir():
                logging.warning("SONAR component is missing: %s", system_dir)
                continue
            files = sorted(
                path
                for path in system_dir.rglob("*")
                if path.is_file() and path.suffix.lower() == ".wav"
            )
            if not files:
                logging.warning("SONAR component contains no WAV files: %s", system_dir)
                continue
            for path in files:
                relative = path.relative_to(system_dir).as_posix()
                encoded = self._quote(Path(relative).with_suffix("").as_posix())
                segment_id = f"sonar-{system}-{encoded}"
                speaker, source_utterance_id = self._speaker_and_source(
                    system, Path(relative).stem
                )
                if self.use_kaldi_ids:
                    if not speaker:
                        raise ValueError(
                            "--use-kaldi-ids requires a known speaker for every selected "
                            f"recording; could not identify one for {path}"
                        )
                    segment_id = f"{speaker}-{segment_id}"

                genuine = system == "real_samples"
                if system == "VALLE" and Path(relative).name.lower().startswith(
                    "valle2_"
                ):
                    acoustic_system = "VALL-E 2"
                else:
                    acoustic_system = system_info["acoustic_system"]

                if genuine:
                    source_type = "read_speech"
                    spoof_det = "bonafide"
                    spoof_system = "sonar-bonafide"
                    spoof_method = None
                    spoof_access = None
                    vocoder = None
                    language = "eng"
                elif system == "AudioGen":
                    source_type = "synth_enviromental_sound"
                    spoof_det = "spoof"
                    spoof_system = "sonar-AudioGen"
                    spoof_method = "TTA"
                    spoof_access = None
                    vocoder = None
                    language = None
                else:
                    source_type = "tts"
                    spoof_det = "spoof"
                    spoof_system = f"sonar-{system}"
                    spoof_method = (
                        None
                        if system in {"FlashSpeech", "NaturalSpeech3", "VoiceBox"}
                        else "TTS"
                    )
                    spoof_access = "LA"
                    vocoder = "Vocos" if "vocos" in path.name.lower() else None
                    language = (
                        "eng" if system in {"OpenAI", "PromptTTS2", "xTTS"} else None
                    )
                    if system == "VALLE" and speaker and speaker.startswith("libri-"):
                        language = "eng"
                    if system == "VALLE" and speaker and speaker.startswith("vctk-"):
                        language = "eng"

                rows.append(
                    {
                        "id": segment_id,
                        "storage_path": str(path.resolve()),
                        "subset": "eval",
                        "dataset": self.dataset_name(),
                        "corpusid": self.dataset_name(),
                        "spoof_det": spoof_det,
                        "spoof_system": spoof_system,
                        "acoustic_system": acoustic_system,
                        "spoof_method": spoof_method,
                        "spoof_access": spoof_access,
                        "vocoder": vocoder,
                        "language": language,
                        "speaker": speaker,
                        "original_bandwidth": None,
                        "source_type": source_type,
                        "neural_codec_resynth": "N",
                        "neural_codec_type": {
                            "AudioGen": "EnCodec",
                            "FlashSpeech": "EnCodec",
                            "NaturalSpeech3": "FACodec",
                            "VALL-E": "EnCodec",
                            "VALL-E 2": "EnCodec",
                        }.get(acoustic_system),
                        "source_utterance_id": source_utterance_id,
                    }
                )

        if not rows:
            raise ValueError(
                f"No recognized SONAR WAV files found under {self.corpus_dir}"
            )
        frame = pd.DataFrame(rows)
        duplicate_ids = frame.loc[frame.id.duplicated(keep=False), "id"].tolist()
        if duplicate_ids:
            raise ValueError(f"Duplicate generated SONAR IDs: {duplicate_ids[:5]}")
        return frame.sort_values("id", kind="stable").reset_index(drop=True)

    def _inspect_recordings(self, recordings: RecordingSet) -> None:
        """Inspect native sample rates and durations using threaded shared helpers.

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
                        f"Could not inspect SONAR audio file: {path}"
                    ) from file_exc
            raise RuntimeError("Failed to inspect SONAR recordings") from exc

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
        """Create a deterministic class table while omitting missing values."""
        labels = (
            fixed if fixed is not None else sorted(values.dropna().astype(str).unique())
        )
        return ClassInfo(pd.DataFrame({"id": labels}))

    @staticmethod
    def _make_key(frame: pd.DataFrame) -> TrialKey:
        """Build a bona-fide versus spoof key for the supplied segment rows."""
        ordered = frame.sort_index(kind="stable")
        targets = ordered["spoof_det"].eq("bonafide").to_numpy()[None, :]
        return TrialKey(["bonafide"], ordered.index.to_numpy(), targets, ~targets)

    def _prepare(self) -> None:
        """Build and save SONAR recordings, segments, classes, and trial keys."""
        metadata = self._discover()
        if not metadata["spoof_det"].eq("bonafide").any():
            raise ValueError("SONAR selection requires usable real_samples recordings")
        if not metadata["spoof_det"].eq("spoof").any():
            raise ValueError("SONAR selection requires at least one generated system")

        recordings = RecordingSet(metadata[["id", "storage_path"]].copy())
        try:
            self._inspect_recordings(recordings)
        except Exception as exc:
            raise RuntimeError(f"Failed to inspect SONAR recordings: {exc}") from exc
        recordings.sort()
        if self.target_sample_freq is not None:
            recordings["target_sample_freq"] = self.target_sample_freq

        ordered = metadata.set_index("id").loc[recordings.index].reset_index()
        rates = recordings["sample_freq"].astype(float).to_numpy()
        ordered["duration"] = recordings["duration"].to_numpy()
        ordered["original_bandwidth"] = rates / 2
        generated_speech = ordered["source_type"].eq("tts")
        ordered["tts_vc_target_speaker"] = ordered["speaker"].where(generated_speech)
        ordered.loc[generated_speech, "speaker"] = pd.NA
        segment_columns = [
            "id",
            "duration",
            "subset",
            "dataset",
            "corpusid",
            "spoof_det",
            "spoof_system",
            "acoustic_system",
            "spoof_method",
            "spoof_access",
            "vocoder",
            "language",
            "speaker",
            "tts_vc_target_speaker",
            "original_bandwidth",
            "source_type",
            "neural_codec_resynth",
            "neural_codec_type",
            "source_utterance_id",
        ]
        segments = SegmentSet(ordered[segment_columns].copy())
        segments.sort()

        classes: Dict[str, ClassInfo] = {
            "spoof_det": self._class_info(
                segments.df["spoof_det"], ["bonafide", "spoof"]
            )
        }
        for column in (
            "spoof_system",
            "acoustic_system",
            "spoof_method",
            "spoof_access",
            "vocoder",
            "language",
            "speaker",
            "source_type",
            "neural_codec_resynth",
            "neural_codec_type",
        ):
            values = segments.df[column]
            if values.notna().any():
                classes[column] = self._class_info(values)

        trials = {"trials_spoof_det_eval": self._make_key(segments.df)}
        for system in sorted(
            metadata.loc[metadata.spoof_det.eq("spoof"), "spoof_system"].unique()
        ):
            system_segments = segments.df.loc[
                segments.df.spoof_det.eq("bonafide")
                | segments.df.spoof_system.eq(system)
            ]
            trials[f"trials_spoof_det_eval_{system.removeprefix('sonar-')}"] = (
                self._make_key(system_segments)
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
            "Prepared %d SONAR files for %s (%s); duration %.2f hours",
            len(segments),
            self.subset,
            segments.df.groupby(["source_type", "spoof_det"]).size().to_dict(),
            segments.df.duration.sum() / 3600,
        )
