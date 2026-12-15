"""VoicePrivacy attacker corpus: LibriSpeech originals and anonymized speech.

System definitions are from README_Modified_LibriSpeech.TXT and:
https://www.voiceprivacychallenge.org/attacker/docs/Attacker_Challenge_Eval_Plan_v2.2.pdf
https://arxiv.org/abs/2404.02677 (B3, B4 and B5)
https://arxiv.org/abs/2409.08913 (T8-5)
https://arxiv.org/abs/2409.04173 (T10-2)
https://www.voiceprivacychallenge.org/vp2024/docs/T12_____NTU-NPU_System_for_Voice_Privacy_2024_Challenge.pdf
https://www.voiceprivacychallenge.org/vp2024/docs/T25_____USTC-PolyU_system_for_the_VoicePrivacy_2024_Challenge.pdf
"""

import logging
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import soundfile as sf
from jsonargparse import ArgumentParser

from ..utils import (
    ClassInfo,
    EnrollmentMap,
    HyperDataset,
    RecordingSet,
    SegmentSet,
    TrialKey,
)
from ..utils.misc import PathLike
from .data_prep import DataPrep
from .spoof_components import add_component_usage


class VoicePrivacyAttackerChallengeDataPrep(DataPrep):
    """Prepare the 2024 release of the first VoicePrivacy attacker challenge.

    Official verification labels identify the source speaker, not the randomly
    assigned output pseudo-speaker. Original training speech belongs to the
    separate LibriSpeech preparation. No audio is copied or modified.

    Attributes:
        corpus_dir (Path): Extracted attacker corpus root.
        output_dir (Path): Destination for the HyperDataset bundle.
        subset (str): Train, dev/eval trials, dev/eval enrollment, or all.
        systems (List[str]): Selected anonymizers and/or ``original``.
        use_kaldi_ids (bool): Prefix segment IDs with the source speaker ID.
        target_sample_freq (Optional[int]): Optional reader resampling rate.
        num_threads (int): Concurrent audio header inspection workers.
    """

    _SUBSETS = ("train", "dev", "eval", "dev_enroll", "eval_enroll", "all")
    # B5/T12 share the ASR VQ-bottleneck conversion family; T25 adds GST style
    # transfer. These ASR bottlenecks are not neural waveform codecs.
    # T10 uses its own codec, not a verified SpeechTokenizer/FACodec checkpoint.
    # T8 has no released per-utterance Whisper-VITS / kNN-VC branch labels.
    # Values: acoustic family, vocoder, codec, spoof method, vocoder/codec use.
    _SYSTEMS = {
        "original": (None, None, None, None, "N", "N"),
        "B3": ("ToucanTTS", "HiFi-GAN", None, "TTS", "Y", "N"),
        "B4": ("Bark", None, "EnCodec", "VC", "N", "Y"),
        "B5": ("VQ-BN-VC", "HiFi-GAN", None, "VC", "Y", "N"),
        "T8-5": (None, "HiFi-GAN", None, None, "Y", "N"),
        "T10-2": ("NPU-NTU-VP2024", None, None, "VC", "N", "Y"),
        "T12-5": ("VQ-BN-VC", "HiFi-GAN", None, "VC", "Y", "N"),
        "T25-1": ("VQ-BN-GST-VC", "HiFi-GAN", None, "VC", "Y", "N"),
    }
    _UTTERANCE = re.compile(r"^(\d+)-(\d+)-(\d+)$")
    _ID_PREFIX = "voiceprivacy2024"

    def __init__(
        self,
        corpus_dir: PathLike,
        output_dir: PathLike,
        subset: str = "eval",
        systems: Optional[List[str]] = None,
        use_kaldi_ids: bool = False,
        target_sample_freq: Optional[int] = None,
        num_threads: int = 10,
    ) -> None:
        """Initialize corpus and selection options.

        Args:
            corpus_dir: Root containing B3/B4/etc. and dev_test_orig.
            output_dir: Destination for the prepared dataset.
            subset: Which official partition(s) to prepare.
            systems: Selected system IDs; None selects all applicable systems.
            use_kaldi_ids: Prefix IDs with LibriSpeech source speaker identity.
            target_sample_freq: Optional downstream reader sample rate.
            num_threads: Concurrent header inspection workers.
        """
        if subset not in self._SUBSETS:
            raise ValueError(f"subset must be one of {self._SUBSETS}, got {subset!r}")
        selected = list(self._SYSTEMS) if systems is None else list(systems)
        if not selected or set(selected) - self._SYSTEMS.keys():
            raise ValueError(
                f"systems must be a nonempty selection of {list(self._SYSTEMS)}"
            )
        if len(selected) != len(set(selected)):
            raise ValueError("systems contains duplicate selections")
        if subset == "train":
            selected = [system for system in selected if system != "original"]
            if not selected:
                raise ValueError(
                    "Original training data uses the LibriSpeech preparation"
                )
        if num_threads < 1:
            raise ValueError("num_threads must be at least 1")
        super().__init__(
            corpus_dir, output_dir, use_kaldi_ids, target_sample_freq, num_threads
        )
        self.subset = subset
        self.systems = selected
        self._metadata_cache: Dict[Path, pd.DataFrame] = {}
        self._directory_cache: Dict[Tuple[str, str, str], Path] = {}

    @staticmethod
    def dataset_name() -> str:
        """Return the registered CLI name."""
        return "voice_privacy_attacker_challenge"

    @staticmethod
    def add_class_args(parser: ArgumentParser) -> None:
        """Add shared and corpus selection arguments.

        Args:
            parser: Parser to extend.
        """
        DataPrep.add_class_args(parser)
        parser.add_argument(
            "--subset",
            choices=VoicePrivacyAttackerChallengeDataPrep._SUBSETS,
            default="eval",
        )
        parser.add_argument(
            "--systems",
            nargs="+",
            choices=list(VoicePrivacyAttackerChallengeDataPrep._SYSTEMS),
            default=None,
            help="Select anonymizers and/or original; default all applicable systems.",
        )

    @staticmethod
    def _read_pairs(path: Path, text: bool = False) -> Dict[str, str]:
        """Read a Kaldi two-field mapping with contextual validation.

        Args:
            path: Source metadata file.
            text: Allow whitespace inside the second field (transcripts).

        Returns:
            Mapping from unique first fields to second fields.
        """
        result = {}
        with path.open(encoding="utf-8-sig") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                fields = line.split(maxsplit=1) if text else line.split()
                if len(fields) != 2 or fields[0] in result:
                    raise ValueError(
                        f"{path}:{line_number}: expected a unique key and value"
                    )
                result[fields[0]] = fields[1].strip()
        if not result:
            raise ValueError(f"Empty metadata file: {path}")
        return result

    def _directory(self, system: str, split: str, role: str) -> Path:
        """Resolve one documented partition directory, including release aliases.

        Args:
            system: Anonymization system or original.
            split: Canonical train/dev/eval split.
            role: train, enroll, trials_f or trials_m.

        Returns:
            Partition directory.
        """
        key = (system, split, role)
        if key in self._directory_cache:
            return self._directory_cache[key]
        if split == "train":
            if system == "original":
                raise ValueError("Original training data is outside this preparation")
            name = "libri360_anon_B4" if system == "B4" else f"train-clean-360_{system}"
        else:
            source = "test" if split == "eval" else "dev"
            name = f"libri_{source}_{'enrolls' if role == 'enroll' else role}"
            if system != "original":
                name += f"_{system}"
        base = self.corpus_dir / (
            "dev_test_orig" if system == "original" else f"{system}/data"
        )
        directory = base / name
        if system == "T25-1" and split == "dev" and role == "enroll":
            alias = base / "libri_dev_enrolls_T5-1"
            if directory.is_dir() and alias.is_dir():
                raise ValueError(
                    f"Ambiguous T25-1 development enrollment: {directory}, {alias}"
                )
            if not directory.is_dir():
                directory = alias
        if not directory.is_dir():
            raise FileNotFoundError(f"VoicePrivacy partition not found: {directory}")
        self._directory_cache[key] = directory
        return directory

    def _metadata(self, system: str, split: str, role: str) -> pd.DataFrame:
        """Read source identities/transcripts, validating B4's shared-ID fallback.

        Args:
            system: Selected system ID.
            split: Canonical split.
            role: Partition role.

        Returns:
            Metadata indexed by original LibriSpeech utterance ID.
        """
        directory = self._directory(system, split, role)
        if directory in self._metadata_cache:
            return self._metadata_cache[directory]
        metadata_dir = directory
        if system == "B4" and not (directory / "utt2spk").is_file():
            metadata_dir = self._directory("B3", split, role)
        speakers = self._read_pairs(metadata_dir / "utt2spk")
        genders = self._read_pairs(metadata_dir / "spk2gender")
        transcripts = self._read_pairs(metadata_dir / "text", text=True)
        if set(transcripts) != set(speakers):
            raise ValueError(f"Transcript and utt2spk IDs differ in {metadata_dir}")
        for utterance, speaker in speakers.items():
            match = self._UTTERANCE.fullmatch(utterance)
            if match is None or match.group(1) != speaker:
                raise ValueError(
                    f"Invalid LibriSpeech utterance/speaker in {metadata_dir}: {utterance} {speaker}"
                )
            if genders.get(speaker, "").lower() not in ("m", "f"):
                raise ValueError(
                    f"Missing/invalid source gender for {speaker} in {metadata_dir}"
                )
            if (
                role in ("trials_f", "trials_m")
                and genders[speaker].lower() != role[-1]
            ):
                raise ValueError(
                    f"Source gender disagrees with partition for {utterance} in {metadata_dir}"
                )
        frame = pd.DataFrame(
            {
                "utterance": list(speakers),
                "raw_speaker": list(speakers.values()),
            }
        ).set_index("utterance", drop=False)
        frame["source_gender"] = frame.raw_speaker.map(genders).str.lower()
        frame["transcript"] = frame.utterance.map(transcripts)
        if role == "enroll":
            path = metadata_dir / "enrolls"
            entries = [
                line.split() for line in path.read_text().splitlines() if line.strip()
            ]
            if any(len(entry) != 1 for entry in entries):
                raise ValueError(f"Expected one enrollment utterance per line: {path}")
            ids = [entry[0] for entry in entries]
            if len(ids) != len(set(ids)) or set(ids) != set(frame.index):
                raise ValueError(
                    f"Enrollment IDs disagree with utt2spk in {metadata_dir}"
                )
        if metadata_dir != directory:
            ids = {path.stem for path in (directory / "wav").glob("*.wav")}
            if ids != set(frame.index):
                raise ValueError(
                    f"B4 audio IDs differ from shared metadata in {directory}: "
                    f"missing={sorted(set(frame.index)-ids)[:5]}, extra={sorted(ids-set(frame.index))[:5]}"
                )
            logging.info(
                "Using validated shared metadata from %s for %s",
                metadata_dir,
                directory,
            )
        self._metadata_cache[directory] = frame
        return frame

    def _partitions(self) -> List[Tuple[str, str]]:
        """Return the canonical split/role pairs selected for output."""
        partitions = []
        if self.subset in ("train", "all"):
            partitions.append(("train", "train"))
        for split in ("dev", "eval"):
            if self.subset in (split, "all"):
                partitions.extend((split, f"trials_{gender}") for gender in ("f", "m"))
            if self.subset in (f"{split}_enroll", "all"):
                partitions.append((split, "enroll"))
        return partitions

    def _segment_id(self, system: str, utterance: str) -> str:
        """Build a stable system-qualified ID independent of selection.

        Args:
            system: Generation condition.
            utterance: Original LibriSpeech utterance ID.

        Returns:
            Unique segment/recording ID.
        """
        identifier = f"{self._ID_PREFIX}-{system}-{utterance}"
        return (
            f"libri-{utterance.split('-')[0]}-{identifier}"
            if self.use_kaldi_ids
            else identifier
        )

    def _model_id(self, system: str, speaker: str) -> str:
        """Qualify an enrollment model by system and real source speaker.

        Args:
            system: Generation condition.
            speaker: Raw LibriSpeech source identity.

        Returns:
            Verification model identifier.
        """
        return f"{self._ID_PREFIX}-{system}-libri-{speaker}"

    def _audio_path(self, system: str, split: str, role: str, utterance: str) -> Path:
        """Resolve audio in place without executing the release's old wav.scp paths.

        Args:
            system: Generation condition.
            split: Canonical split.
            role: Partition role.
            utterance: Original utterance ID.

        Returns:
            Absolute waveform path; inspection checks that it is readable.
        """
        if system != "original":
            return self._directory(system, split, role) / "wav" / f"{utterance}.wav"
        source = "test" if split == "eval" else "dev"
        root = self.corpus_dir / "dev_test_orig" / f"libri_{source}" / "wav"
        candidates = [root / f"{utterance}.wav", root / utterance / f"{utterance}.wav"]
        found = [path for path in candidates if path.is_file()]
        if len(found) != 1:
            raise ValueError(
                f"Expected one original audio file for {utterance}; found {found} under {root}"
            )
        return found[0]

    def _discover(self) -> pd.DataFrame:
        """Assemble selected utterances and generation metadata without reading audio."""
        self._metadata_cache.clear()
        self._directory_cache.clear()
        frames = []
        for split, role in self._partitions():
            for system in self.systems:
                if split == "train" and system == "original":
                    continue
                source = self._metadata(system, split, role).copy()
                acoustic, vocoder, codec, method, _, _ = self._SYSTEMS[system]
                original = system == "original"
                source["id"] = [self._segment_id(system, uid) for uid in source.index]
                source["storage_path"] = [
                    str(self._audio_path(system, split, role, uid).absolute())
                    for uid in source.index
                ]
                source["librispeech_speaker"] = "libri-" + source.raw_speaker
                source["speaker"] = (
                    source.librispeech_speaker if original or method == "VC" else None
                )
                source["tts_vc_target_speaker"] = None
                source["gender"] = source.source_gender if original else None
                source["original_segment"] = source.utterance
                source["librispeech_segment"] = "librispeech-" + source.utterance
                source["chapter"] = source.utterance.str.split("-").str[1]
                source["condition"] = system
                source["subset"] = split
                source["role"] = "trials" if role.startswith("trials_") else role
                source["source_subset"] = {
                    "train": "train-clean-360",
                    "dev": "dev-clean",
                    "eval": "test-clean",
                }[split]
                source["spoof_det"] = "bonafide" if original else "spoof"
                source["original_label"] = "original" if original else "anonymized"
                source["spoof_system"] = (
                    None if original else f"{self._ID_PREFIX}-{system}"
                )
                source["spoof_method"] = method
                source["spoof_access"] = None if original else "LA"
                source["acoustic_system"] = acoustic
                source["deepfake_model"] = None
                source["vocoder"] = vocoder
                source["neural_codec_type"] = codec
                source["vocoder_resynth"] = "N"
                source["neural_codec_resynth"] = "N"
                source["source_type"] = (
                    "read_speech"
                    if original
                    else {"TTS": "tts", "VC": "vc"}.get(method)
                )
                source["language"] = "eng"
                source["dataset"] = self.dataset_name()
                source["corpusid"] = "librivox"
                frames.append(source.reset_index(drop=True))
        frame = pd.concat(frames, ignore_index=True)
        if frame.id.duplicated().any():
            ids = frame.loc[frame.id.duplicated(keep=False), "id"].head().tolist()
            raise ValueError(
                f"Overlapping VoicePrivacy partitions contain duplicate IDs: {ids}"
            )
        return frame.set_index("id", drop=False).sort_index()

    @staticmethod
    def _inspect_chunk(frame: pd.DataFrame) -> Dict[str, Tuple[int, float]]:
        """Read audio headers for one bounded worker chunk.

        Args:
            frame: Recording IDs and storage paths.

        Returns:
            Sample rate and duration indexed by recording ID.
        """
        result = {}
        for identifier, path in zip(frame.id, frame.storage_path):
            try:
                info = sf.info(path)
                if info.frames <= 0 or info.samplerate <= 0 or info.channels != 1:
                    raise ValueError(
                        "Expected nonempty mono audio with a positive sample rate"
                    )
            except Exception as exc:
                raise RuntimeError(
                    f"Cannot inspect VoicePrivacy recording {identifier}: {path}"
                ) from exc
            result[identifier] = (info.samplerate, info.duration)
        return result

    def _inspect_recordings(self, recordings: RecordingSet) -> None:
        """Inspect actual audio concurrently, ignoring copied source durations.

        Args:
            recordings: Recording table to populate in place.
        """
        chunks = np.array_split(
            np.arange(len(recordings)), min(self.num_threads, len(recordings))
        )
        with ThreadPoolExecutor(max_workers=len(chunks)) as pool:
            parts = pool.map(
                self._inspect_chunk, (recordings.df.iloc[indices] for indices in chunks)
            )
            inspected = {
                identifier: info for part in parts for identifier, info in part.items()
            }
        recordings["sample_freq"] = [
            inspected[identifier][0] for identifier in recordings.index
        ]
        recordings["duration"] = [
            inspected[identifier][1] for identifier in recordings.index
        ]

    def _read_trials(self, system: str, split: str, gender: str) -> pd.DataFrame:
        """Validate a source-speaker verification protocol and remap identifiers.

        Args:
            system: Selected system.
            split: Dev or eval.
            gender: Source-gender trial condition, f or m.

        Returns:
            Model/segment pairs and official target/nontarget labels.
        """
        directory = self._directory(system, split, f"trials_{gender}")
        path = directory / "trials"
        if system == "B4" and not path.is_file():
            path = self._directory("B3", split, f"trials_{gender}") / "trials"
        metadata = self._metadata(system, split, f"trials_{gender}")
        enrollment = self._metadata(system, split, "enroll")
        models = set(enrollment.raw_speaker)
        rows = []
        seen = set()
        with path.open() as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                fields = line.split()
                if len(fields) != 3:
                    raise ValueError(
                        f"{path}:{line_number}: expected model, utterance, label"
                    )
                model, utterance, label = fields
                if (
                    model not in models
                    or utterance not in metadata.index
                    or label not in ("target", "nontarget")
                ):
                    raise ValueError(f"{path}:{line_number}: invalid trial {fields}")
                if (model, utterance) in seen or (label == "target") != (
                    model == metadata.loc[utterance, "raw_speaker"]
                ):
                    raise ValueError(
                        f"{path}:{line_number}: duplicate or inconsistent trial {fields}"
                    )
                seen.add((model, utterance))
                rows.append(
                    (
                        self._model_id(system, model),
                        self._segment_id(system, utterance),
                        label,
                    )
                )
        if not rows:
            raise ValueError(f"Empty verification protocol: {path}")
        return pd.DataFrame(rows, columns=["modelid", "segmentid", "targettype"])

    @staticmethod
    def _sv_key(frame: pd.DataFrame) -> TrialKey:
        """Build a sparse-in-meaning dense key preserving only listed trials.

        Args:
            frame: Protocol model/segment IDs and target types.

        Returns:
            Speaker-verification trial key.
        """
        models = sorted(frame.modelid.unique())
        segments = sorted(frame.segmentid.unique())
        model_indices = frame.modelid.map(
            {model: i for i, model in enumerate(models)}
        ).to_numpy()
        segment_indices = frame.segmentid.map(
            {segment: i for i, segment in enumerate(segments)}
        ).to_numpy()
        tar = np.zeros((len(models), len(segments)), dtype=bool)
        non = np.zeros_like(tar)
        target = frame.targettype.eq("target").to_numpy()
        tar[model_indices[target], segment_indices[target]] = True
        non[model_indices[~target], segment_indices[~target]] = True
        return TrialKey(models, segments, tar, non)

    @staticmethod
    def _spoof_key(frame: pd.DataFrame) -> TrialKey:
        """Build an original-versus-anonymized speech detection key.

        Args:
            frame: Selected trial segments.

        Returns:
            Key with original speech as target and anonymized speech as nontarget.
        """
        frame = frame.sort_index()
        tar = frame.spoof_det.eq("bonafide").to_numpy()[None, :]
        return TrialKey(["bonafide"], frame.index.to_numpy(), tar, ~tar)

    def _protocols(
        self, frame: pd.DataFrame
    ) -> Tuple[Dict[str, EnrollmentMap], Dict[str, TrialKey]]:
        """Construct official verification and additional spoof-detection tables.

        Args:
            frame: Selected metadata indexed by final segment ID.

        Returns:
            Enrollment maps and trial keys.
        """
        enrollments, trials = {}, {}
        for split in ("dev", "eval"):
            split_frame = frame.loc[frame.subset.eq(split)]
            for system in self.systems:
                enrolled = split_frame.loc[
                    split_frame.condition.eq(system) & split_frame.role.eq("enroll")
                ]
                if not enrolled.empty:
                    enrollments[f"enroll_{split}_{system}"] = EnrollmentMap(
                        pd.DataFrame(
                            {
                                "id": [
                                    self._model_id(system, speaker)
                                    for speaker in enrolled.raw_speaker
                                ],
                                "segmentid": enrolled.id.to_numpy(),
                            }
                        )
                    )
                selected = split_frame.loc[
                    split_frame.condition.eq(system) & split_frame.role.eq("trials")
                ]
                if selected.empty:
                    continue
                protocols = []
                for gender in ("f", "m"):
                    protocol = self._read_trials(system, split, gender)
                    if not set(protocol.segmentid).issubset(selected.index):
                        raise ValueError(
                            f"Unresolved {split}/{system}/{gender} trial segment IDs"
                        )
                    protocols.append(protocol)
                    trials[f"trials_sv_{split}_{system}_{gender}"] = self._sv_key(
                        protocol
                    )
                trials[f"trials_sv_{split}_{system}"] = self._sv_key(
                    pd.concat(protocols, ignore_index=True)
                )
            trial_segments = split_frame.loc[split_frame.role.eq("trials")]
            if trial_segments.spoof_det.nunique() < 2:
                continue
            trials[f"trials_spoof_det_{split}"] = self._spoof_key(trial_segments)
            for system in self.systems:
                if system != "original":
                    selection = trial_segments.loc[
                        trial_segments.condition.isin(("original", system))
                    ]
                    trials[f"trials_spoof_det_{split}_{system}"] = self._spoof_key(
                        selection
                    )
        return enrollments, trials

    def _prepare(self) -> None:
        """Inspect selected recordings and save the complete metadata bundle."""
        metadata = self._discover()
        recordings = RecordingSet(metadata[["id", "storage_path"]].copy())
        self._inspect_recordings(recordings)
        if self.target_sample_freq is not None:
            recordings["target_sample_freq"] = self.target_sample_freq
        metadata["duration"] = recordings["duration"]
        metadata["original_bandwidth"] = recordings["sample_freq"] / 2
        enrollments, trials = self._protocols(metadata)
        segments = SegmentSet(
            metadata.drop(columns=["storage_path", "raw_speaker", "utterance"]).copy()
        )
        class_columns = (
            "speaker",
            "librispeech_speaker",
            "tts_vc_target_speaker",
            "gender",
            "source_gender",
            "language",
            "source_type",
            "condition",
            "spoof_det",
            "original_label",
            "spoof_system",
            "spoof_method",
            "spoof_access",
            "acoustic_system",
            "deepfake_model",
            "vocoder",
            "neural_codec_type",
            "vocoder_resynth",
            "neural_codec_resynth",
        )
        classes = {
            column: ClassInfo(
                pd.DataFrame({"id": sorted(segments[column].dropna().unique())})
            )
            for column in class_columns
            if segments[column].notna().any()
        }
        classes.update(
            add_component_usage(
                segments,
                vocoder_default=segments["condition"].map(
                    {system: values[4] for system, values in self._SYSTEMS.items()}
                ),
                neural_codec_default=segments["condition"].map(
                    {system: values[5] for system, values in self._SYSTEMS.items()}
                ),
                known_originals=segments["condition"].eq("original"),
            )
        )
        HyperDataset(
            segments=segments,
            recordings=recordings,
            classes=classes,
            enrollments=enrollments,
            trials=trials,
            sparse_trials=False,
        ).save(self.output_dir)
        logging.info(
            "Prepared %d VoicePrivacy recordings for %s: %s",
            len(segments),
            self.subset,
            metadata.groupby(["subset", "condition", "role"]).size().to_dict(),
        )
