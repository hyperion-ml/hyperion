"""Data preparation for the DFADD text-to-speech spoofing corpus."""

import logging
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from jsonargparse import ArgumentParser

from ..utils import ClassInfo, HyperDataset, RecordingSet, SegmentSet, TrialKey
from ..utils.misc import PathLike
from .data_prep import DataPrep
from .spoof_components import add_component_usage


class DFADDDataPrep(DataPrep):
    """Convert extracted DFADD protocols and audio into a Hyperion dataset.

    Shared VCTK bona-fide recordings are included once, and generated speech is
    labeled by synthesis model. Missing files referenced by a protocol are
    logged and skipped before audio inspection.

    Attributes:
        corpus_dir (Path): Extracted DFADD corpus root.
        output_dir (Path): Destination for the HyperDataset bundle.
        subset (str): Requested train, dev, eval, or all partitions.
        tts_models (List[str]): Selected synthesis systems.
        use_kaldi_ids (bool): Whether to prefix IDs with normalized speaker IDs.
        target_sample_freq (Optional[int]): Optional downstream resampling rate.
        num_threads (int): Workers used to inspect recordings.
    """

    _MODELS = {
        "GradTTS": ("DATASET_GradTTS", "_GradTTS", "Grad-TTS", "HiFi-GAN"),
        "MatchaTTS": ("DATASET_MatchaTTS", "_matcha", "MatchaTTS", None),
        "NaturalSpeech2": (
            "DATASET_NaturalSpeech2",
            "_NaturalSpeech2",
            "NaturalSpeech2",
            None,
        ),
        "PflowTTS": ("DATASET_PflowTTS", "_pflow", "PFlowTTS", "HiFi-GAN"),
        "StyleTTS2": ("DATASET_StyleTTS2", "_StyleTTS2", "StyleTTS2", None),
    }
    _SPLITS = {"train": "train", "dev": "valid", "eval": "test"}
    _SUBSETS = ("train", "dev", "eval", "all")
    _UTTERANCE_RE = re.compile(
        r"^(?P<speaker>[A-Za-z][A-Za-z0-9]*)_(?P<index>\d+)(?P<suffix>.*)$"
    )

    def __init__(
        self,
        corpus_dir: PathLike,
        output_dir: PathLike,
        subset: str = "all",
        tts_models: Optional[Sequence[str]] = None,
        use_kaldi_ids: bool = False,
        target_sample_freq: Optional[int] = None,
        num_threads: int = 10,
    ) -> None:
        if subset not in self._SUBSETS:
            raise ValueError(f"subset must be one of {self._SUBSETS}, got {subset!r}")
        models = list(self._MODELS) if tts_models is None else list(tts_models)
        unknown = sorted(set(models) - set(self._MODELS))
        if unknown:
            raise ValueError(f"Unknown DFADD TTS models: {unknown}")
        if not models:
            raise ValueError("At least one DFADD TTS model must be selected")
        if num_threads < 1:
            raise ValueError("num_threads must be at least 1")
        super().__init__(
            corpus_dir, output_dir, use_kaldi_ids, target_sample_freq, num_threads
        )
        self.subset = subset
        self.tts_models = [model for model in self._MODELS if model in set(models)]

    @staticmethod
    def dataset_name() -> str:
        """Return the registered CLI dataset name."""
        return "dfadd"

    @staticmethod
    def add_class_args(parser: ArgumentParser) -> None:
        """Add common and DFADD-specific command-line arguments.

        Args:
            parser: Argument parser to extend.
        """
        DataPrep.add_class_args(parser)
        parser.add_argument("--subset", choices=DFADDDataPrep._SUBSETS, default="all")
        parser.add_argument(
            "--tts-models",
            nargs="+",
            choices=list(DFADDDataPrep._MODELS),
            default=list(DFADDDataPrep._MODELS),
            help="One or more DFADD synthesis systems to include (default: all).",
        )

    def _selected_splits(self) -> List[Tuple[str, str]]:
        """Return normalized and source split names in stable order."""
        subsets = (
            self._SPLITS
            if self.subset == "all"
            else {self.subset: self._SPLITS[self.subset]}
        )
        return list(subsets.items())

    def _speaker_id(self, source_speaker: str) -> str:
        """Map VCTK speaker directory names to the current Hyperion VCTK IDs."""
        if not re.fullmatch(r"[ps]\d+", source_speaker):
            raise ValueError(f"Invalid VCTK speaker identifier: {source_speaker!r}")
        return f"vctk-{source_speaker}"

    def _segment_id(self, stem: str, source_speaker: str) -> str:
        """Construct the corpus-prefixed, optionally Kaldi-style segment ID."""
        segment_id = f"dfadd-{stem}"
        if self.use_kaldi_ids:
            segment_id = f"{self._speaker_id(source_speaker)}-{segment_id}"
        return segment_id

    def _parse_protocol(
        self, path: Path, model: str, subset: str
    ) -> List[Dict[str, str]]:
        """Read and validate one released five-column protocol.

        Args:
            path: Protocol text file.
            model: Synthesis system whose protocol is being read.
            subset: Normalized partition name.

        Returns:
            Validated protocol entries.
        """
        if not path.is_file():
            raise FileNotFoundError(f"Required DFADD protocol is missing: {path}")
        entries: Dict[str, Dict[str, str]] = {}
        expected_suffix = self._MODELS[model][1]
        with path.open(encoding="utf-8") as stream:
            for line_num, raw_line in enumerate(stream, start=1):
                fields = raw_line.split()
                if not fields:
                    continue
                if len(fields) != 5:
                    raise ValueError(
                        f"{path}:{line_num}: expected five fields, got {len(fields)}"
                    )
                source_speaker, stem, _, _, label = fields
                match = self._UTTERANCE_RE.fullmatch(stem)
                if match is None or match.group("speaker") != source_speaker:
                    raise ValueError(
                        f"{path}:{line_num}: invalid utterance/speaker pair {stem!r}, {source_speaker!r}"
                    )
                if label not in {"bonafide", "spoof"}:
                    raise ValueError(f"{path}:{line_num}: unsupported label {label!r}")
                suffix = match.group("suffix")
                if (label == "spoof" and suffix != expected_suffix) or (
                    label == "bonafide" and suffix
                ):
                    raise ValueError(
                        f"{path}:{line_num}: filename suffix {suffix!r} conflicts with {label} protocol for {model}"
                    )
                entry = {
                    "source_speaker": source_speaker,
                    "stem": stem,
                    "label": label,
                    "subset": subset,
                    "model": model if label == "spoof" else "bonafide",
                }
                previous = entries.get(stem)
                if previous is not None:
                    raise ValueError(
                        f"{path}:{line_num}: duplicate protocol entry for {stem!r}"
                    )
                entries[stem] = entry
        return list(entries.values())

    def _discover(self) -> pd.DataFrame:
        """Resolve selected protocol entries, deduplicate bona-fide audio, skip misses."""
        if not self.corpus_dir.is_dir():
            raise FileNotFoundError(
                f"DFADD corpus directory not found: {self.corpus_dir}"
            )
        rows: Dict[str, Dict[str, object]] = {}
        speaker_subsets: Dict[str, str] = {}
        missing: Dict[Tuple[str, str], set] = {}
        usable_bonafide: Counter = Counter()
        available_audio: Dict[Tuple[str, str], set] = {}
        for subset, source_split in self._selected_splits():
            for model in self.tts_models:
                model_dir = self.corpus_dir / self._MODELS[model][0]
                if not model_dir.is_dir():
                    raise FileNotFoundError(
                        f"Required DFADD model directory is missing: {model_dir}"
                    )
                if not (model_dir / source_split).is_dir():
                    raise FileNotFoundError(
                        f"Required DFADD audio directory is missing: {model_dir / source_split}"
                    )
                bona_dir = self.corpus_dir / "DATASET_VCTK_BONAFIDE" / source_split
                if not bona_dir.is_dir():
                    raise FileNotFoundError(
                        f"Required DFADD bonafide directory is missing: {bona_dir}"
                    )
                attack_dir = model_dir / source_split
                available_audio[(source_split, model)] = {
                    path.name for path in attack_dir.glob("*.flac")
                }
                bona_key = (source_split, "bonafide")
                if bona_key not in available_audio:
                    available_audio[bona_key] = {
                        path.name for path in bona_dir.glob("*.wav")
                    }
                protocol = model_dir / f"{source_split}.txt"
                entries = self._parse_protocol(protocol, model, subset)
                model_spoof = 0
                for entry in entries:
                    source_speaker = entry["source_speaker"]
                    stem = entry["stem"]
                    label = entry["label"]
                    attack_model = entry["model"]
                    if label == "spoof":
                        storage_path = attack_dir / f"{stem}.flac"
                    else:
                        storage_path = bona_dir / f"{stem}.wav"
                    file_group = model if label == "spoof" else "bonafide"
                    if (
                        storage_path.name
                        not in available_audio[(source_split, file_group)]
                    ):
                        missing.setdefault(
                            (subset, model if label == "spoof" else "bonafide"), set()
                        ).add(stem)
                        continue
                    if label == "bonafide":
                        usable_bonafide[(subset, model)] += 1
                    prior_subset = speaker_subsets.setdefault(source_speaker, subset)
                    if prior_subset != subset:
                        raise ValueError(
                            f"VCTK speaker {source_speaker} occurs in both {prior_subset} and {subset}"
                        )
                    segment_id = self._segment_id(stem, source_speaker)
                    row = {
                        "id": segment_id,
                        "storage_path": str(storage_path.absolute()),
                        "source_speaker": source_speaker,
                        "speaker": self._speaker_id(source_speaker),
                        "original_segment": stem,
                        "vctk_segment": stem if label == "bonafide" else pd.NA,
                        "subset": subset,
                        "dataset": self.dataset_name(),
                        "corpusid": self.dataset_name(),
                        "language": "eng",
                        "spoof_det": "bonafide" if label == "bonafide" else "spoof",
                        "spoof_system": (
                            "dfadd-bonafide"
                            if label == "bonafide"
                            else f"dfadd-{attack_model}"
                        ),
                        "acoustic_system": (
                            pd.NA
                            if label == "bonafide"
                            else self._MODELS[attack_model][2]
                        ),
                        "spoof_method": pd.NA if label == "bonafide" else "TTS",
                        "spoof_access": pd.NA if label == "bonafide" else "LA",
                        "vocoder": (
                            pd.NA
                            if label == "bonafide"
                            else self._MODELS[attack_model][3]
                        ),
                        "neural_codec_type": (
                            "HiFi-Codec"
                            if label != "bonafide" and attack_model == "NaturalSpeech2"
                            else pd.NA
                        ),
                        "neural_codec_resynth": "N",
                        "_model": attack_model,
                    }
                    previous = rows.get(segment_id)
                    if previous is not None:
                        if (
                            previous["storage_path"] != row["storage_path"]
                            or previous["spoof_det"] != row["spoof_det"]
                        ):
                            raise ValueError(
                                f"Conflicting DFADD protocol metadata for {stem}"
                            )
                        if label == "spoof":
                            raise ValueError(
                                f"Duplicate DFADD spoof entry across protocols: {stem}"
                            )
                        continue
                    rows[segment_id] = row
                    if label == "spoof":
                        model_spoof += 1
                if model_spoof == 0:
                    raise ValueError(
                        f"No usable DFADD spoof recordings for {model} in {subset}"
                    )
                if usable_bonafide[(subset, model)] == 0:
                    raise ValueError(f"No usable DFADD bonafide recordings in {subset}")
        for (subset, model), stems in sorted(missing.items()):
            logging.warning(
                "Skipped %d unique missing DFADD files in %s for %s",
                len(stems),
                subset,
                model,
            )
        frame = pd.DataFrame(rows.values())
        if frame.empty:
            raise ValueError("No usable DFADD protocol recordings were found")
        duplicates = frame.loc[frame["id"].duplicated(keep=False), "id"].tolist()
        if duplicates:
            raise ValueError(f"Duplicate generated DFADD IDs: {duplicates[:5]}")
        return frame.sort_values("id", kind="stable").reset_index(drop=True)

    @staticmethod
    def _class_info(
        values: Sequence[str], fixed_order: Optional[Sequence[str]] = None
    ) -> ClassInfo:
        """Construct deterministic class vocabularies."""
        ordered = list(fixed_order) if fixed_order is not None else sorted(set(values))
        return ClassInfo(
            pd.DataFrame({"id": ordered, "class_idx": range(len(ordered))})
        )

    @staticmethod
    def _make_key(frame: pd.DataFrame) -> TrialKey:
        """Build a bonafide-versus-spoof detection key from sorted segments."""
        ordered = frame.sort_index(kind="stable")
        tar = ordered["spoof_det"].eq("bonafide").to_numpy()[None, :]
        return TrialKey(["bonafide"], ordered["id"].to_numpy(), tar, ~tar)

    def _inspect_recordings(self, recordings: RecordingSet) -> None:
        """Read native sample rates and durations using the shared audio reader.

        Args:
            recordings: Recording manifest to inspect and update.
        """
        num_workers = min(self.num_threads, len(recordings))
        chunks = np.array_split(recordings.index.to_numpy(), num_workers)
        futures = []
        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            for ids in chunks:
                part = RecordingSet(recordings.df.loc[ids].reset_index(drop=True))
                futures.append(pool.submit(RecordingSet._get_durations, part, 1, 1))
            results = [future.result() for future in as_completed(futures)]

        inspected = {
            recording_id: (sample_freq, duration)
            for ids, sample_freqs, durations in results
            for recording_id, sample_freq, duration in zip(ids, sample_freqs, durations)
        }
        recordings["sample_freq"] = [inspected[key][0] for key in recordings.index]
        recordings["duration"] = [inspected[key][1] for key in recordings.index]

    def _prepare(self) -> None:
        """Create and save recording, segment, class, and evaluation trial tables."""
        metadata = self._discover()
        recording_frame = metadata[["id", "storage_path"]].copy()
        recordings = RecordingSet(recording_frame)
        try:
            self._inspect_recordings(recordings)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to inspect DFADD audio recordings: {exc}"
            ) from exc
        recordings.sort()
        if self.target_sample_freq is not None:
            recordings["target_sample_freq"] = self.target_sample_freq
        metadata = metadata.set_index("id").loc[recordings.index].reset_index()
        rates = recordings["sample_freq"].astype(float).to_numpy()
        segment_data = metadata.drop(
            columns=["storage_path", "source_speaker", "_model"]
        )
        segment_data["duration"] = recordings["duration"].to_numpy()
        segment_data["original_bandwidth"] = rates / 2
        tts = segment_data["spoof_method"].eq("TTS")
        segment_data["tts_vc_target_speaker"] = segment_data["speaker"].where(tts)
        segment_data.loc[tts, "speaker"] = pd.NA
        segments = SegmentSet(segment_data)
        segments.sort()

        classes = {
            "speaker": self._class_info(segments["speaker"].dropna().tolist()),
            "language": self._class_info(segments["language"].dropna().tolist()),
            "spoof_det": self._class_info([], ("bonafide", "spoof")),
        }
        for column in (
            "spoof_system",
            "acoustic_system",
            "spoof_method",
            "spoof_access",
            "vocoder",
            "neural_codec_type",
            "neural_codec_resynth",
        ):
            values = segments[column].dropna().astype(str).tolist()
            if values:
                classes[column] = self._class_info(values)
        trials = {}
        for subset in ("dev", "eval"):
            split_frame = segments.df.loc[segments["subset"] == subset]
            if split_frame.empty:
                continue
            trials[f"trials_spoof_det_{subset}"] = self._make_key(split_frame)
            for model in self.tts_models:
                # `_model` is internal discovery metadata, not a segment column.
                model_ids = metadata.loc[
                    (metadata["subset"] == subset)
                    & (metadata["spoof_system"] == f"dfadd-{model}"),
                    "id",
                ]
                key_frame = split_frame.loc[split_frame.index.isin(model_ids)]
                if not key_frame.empty:
                    bonafide_ids = split_frame.index[
                        split_frame["spoof_det"] == "bonafide"
                    ]
                    key_frame = segments.df.loc[
                        list(bonafide_ids) + list(key_frame.index)
                    ]
                    trials[f"trials_spoof_det_{subset}_{model}"] = self._make_key(
                        key_frame
                    )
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
        logging.info(
            "Prepared %d DFADD segments from %d recordings (%s); duration %.2f hours; "
            "sample rates %s; trials %s",
            len(segments),
            len(recordings),
            segments.df.groupby(["subset", "spoof_det"]).size().to_dict(),
            segments["duration"].sum() / 3600,
            dict(sorted(Counter(recordings["sample_freq"].astype(int)).items())),
            {name: len(key.seg_set) for name, key in trials.items()},
        )
