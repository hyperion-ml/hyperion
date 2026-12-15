"""
Copyright 2024 Johns Hopkins University  (Author: Jesus Villalba)
Apache 2.0  (http://www.apache.org/licenses/LICENSE-2.0)
"""

import logging
import re
from itertools import repeat
from pathlib import Path
from typing import Any, Dict, Optional, Union

# import numpy as np
import pandas as pd
import soundfile as sf
from jsonargparse import ActionYesNo, ArgumentParser

from ..utils import ClassInfo, HyperDataset, RecordingSet, SegmentSet
from ..utils.misc import PathLike
from .hf_dataset import HFDatasetDataPrep
from .spoof_components import CODEC_VOCODER_USAGE, add_component_usage


class CodecFakeWuDataPrep(HFDatasetDataPrep):
    """
    Prepares the Fake Codec dataset from Hugging Face into structured metadata tables.

    Attributes:
        hf_data_path (str | Path | None): Hugging Face dataset ID.
        corpus_dir (PathLike): Directory where audio is extracted.
        subset (str): Speaker-disjoint partition: ``all``, ``train``, ``dev``, or ``eval``.
        output_dir (PathLike): Output directory.
        use_kaldi_ids (bool): Whether to prepend speaker ID to segment ID.
        target_sample_freq (Optional[int]): Target sample rate.
        force_download (bool): Whether to overwrite cached data.
    """

    _DEV_SPEAKERS = {"p226", "p229"}
    _EVAL_SPEAKERS = {"p227", "p228"}
    _SUBSETS = {"all", "train", "dev", "eval"}
    _CODEC_FAMILIES = (
        ("academicodec_hifi_", "HiFi-Codec"),
        ("audiodec_", "AudioDec"),
        ("descript-audio-codec-", "DAC"),
        ("encodec_", "EnCodec"),
        ("funcodec-", "FunCodec"),
    )
    _ORIGINAL_LABELS = {"bonafide", "genuine", "real", "original"}
    _RECONSTRUCTION_LABELS = {"spoof", "spoofing", "fake", "reconstructed"}

    def __init__(
        self,
        hf_data_path: Union[PathLike, None],
        corpus_dir: PathLike,
        output_dir: PathLike,
        use_kaldi_ids: bool = False,
        target_sample_freq: Optional[int] = None,
        num_threads: int = 10,
        force_download: bool = False,
        cache_dir: Optional[str] = None,
        subset: str = "all",
    ):
        """
        Initialize CodecFakeWuDataPrep instance.
        """
        if subset not in self._SUBSETS:
            raise ValueError(
                f"subset must be one of {sorted(self._SUBSETS)}, got {subset!r}"
            )
        super().__init__(
            hf_data_path,
            corpus_dir,
            config=None,
            split=subset,
            output_dir=output_dir,
            use_kaldi_ids=False,
            target_sample_freq=target_sample_freq,
            num_threads=num_threads,
            force_download=force_download,
            cache_dir=cache_dir,
        )
        self.subset = subset

    @staticmethod
    def dataset_name() -> str:
        """Returns the dataset identifier name."""
        return "codec_fake_wu"

    @staticmethod
    def add_class_args(parser: ArgumentParser) -> None:
        """Adds CLI arguments for CodecFakeWuDataPrep."""
        HFDatasetDataPrep.add_class_args(parser)
        parser.add_argument(
            "--subset",
            choices=sorted(CodecFakeWuDataPrep._SUBSETS),
            default="all",
            help=(
                "Speaker-disjoint split from the CodecFake paper. The source "
                "metadata split field is ignored because all rows are marked train."
            ),
        )

    def _select_subset(self, df_meta: pd.DataFrame) -> pd.DataFrame:
        """Select a paper-defined speaker partition from extracted metadata.

        Args:
            df_meta: Extracted CodecFake metadata.

        Returns:
            A copy containing rows for the selected speaker partition.
        """
        if "speaker" not in df_meta:
            raise ValueError("CodecFake metadata must contain a speaker column")

        speakers = df_meta["speaker"].astype("string")
        if self.subset == "all":
            selected = df_meta.copy()
        elif self.subset == "dev":
            missing = self._DEV_SPEAKERS - set(speakers.dropna())
            if missing:
                raise ValueError(
                    f"CodecFake dev speakers are missing from metadata: {sorted(missing)}"
                )
            selected = df_meta.loc[speakers.isin(self._DEV_SPEAKERS)].copy()
        elif self.subset == "eval":
            missing = self._EVAL_SPEAKERS - set(speakers.dropna())
            if missing:
                raise ValueError(
                    f"CodecFake eval speakers are missing from metadata: {sorted(missing)}"
                )
            selected = df_meta.loc[speakers.isin(self._EVAL_SPEAKERS)].copy()
        else:
            held_out = self._DEV_SPEAKERS | self._EVAL_SPEAKERS
            selected = df_meta.loc[~speakers.isin(held_out)].copy()

        if selected.empty:
            raise ValueError(f"CodecFake subset {self.subset!r} is empty")
        logging.info(
            "Selected CodecFake %s subset: %d rows from %d speakers",
            self.subset,
            len(selected),
            selected["speaker"].nunique(),
        )
        return selected

    def extract_hf_item(self, item: Dict[str, Any], extract_dir: PathLike):
        """
        Extracts metadata and saves audio for a single Hugging Face dataset row.

        Args:
            item (Dict[str, Any]): A single row from the HF dataset.
            extract_dir (PathLike): Directory to save the audio.

        Returns:
            Dict[str, Any]: Metadata including ID, duration, codec, etc.
        """
        seg_id = Path(item["audio"]["path"]).with_suffix("")
        audio_dir = extract_dir / "audio"
        if not audio_dir.is_dir():
            audio_dir.mkdir(parents=True)
        storage_path = str(audio_dir / Path(item["audio"]["path"]).with_suffix(".flac"))
        storage_path_suffix = re.sub(str(self.corpus_dir), "", storage_path)[1:]
        audio = item["audio"]["array"]
        fs = item["audio"]["sampling_rate"]
        duration = len(audio) / fs
        output_item = {
            "id": seg_id,
            "storage_path": storage_path_suffix,
            "speaker": item["speaker_id"],
            "codec": item["codec_name"],
            "sample_freq": fs,
            "spoof_det": item["label"],
            "original_label": item["label"],
            "language": "eng",
            "spoof_access": None,
            "duration": duration,
        }
        sf.write(storage_path, audio, samplerate=fs)
        return output_item

    @staticmethod
    def _is_null(value: Any) -> bool:
        """Return whether a scalar metadata value is null."""
        return value is None or pd.isna(value)

    @classmethod
    def _codec_type(cls, codec: Any) -> Optional[str]:
        """Map a source codec configuration to its normalized codec family."""
        if cls._is_null(codec) or not str(codec).strip():
            return None
        codec = str(codec).strip()
        if codec == "genuine":
            return None
        if codec == "SpeechTokenizer":
            return "SpeechTokenizer"
        for prefix, family in cls._CODEC_FAMILIES:
            if codec.startswith(prefix):
                return family
        return "unknown_codec"

    @classmethod
    def _normalize_metadata(cls, df_meta: pd.DataFrame) -> pd.DataFrame:
        """Normalize CodecFake labels while preserving source metadata.

        Args:
            df_meta: Cached or freshly extracted source metadata.

        Returns:
            A normalized copy of the source metadata.

        Raises:
            ValueError: If a row has ambiguous or contradictory label/codec data.
        """
        normalized = df_meta.copy()
        labels = []
        resynth_flags = []
        codec_types = []
        source_labels = []
        original_spoof_labels = []

        codec_values = normalized["codec"] if "codec" in normalized else repeat(None)
        source_values = (
            normalized["original_label"]
            if "original_label" in normalized
            else repeat(None)
        )
        spoof_values = (
            normalized["spoof_det"] if "spoof_det" in normalized else repeat(None)
        )
        flag_values = (
            normalized["neural_codec_resynth"]
            if "neural_codec_resynth" in normalized
            else repeat(None)
        )

        for codec, source_label, spoof_label, prior_flag in zip(
            codec_values, source_values, spoof_values, flag_values
        ):
            has_codec = not cls._is_null(codec) and bool(str(codec).strip())
            codec_name = str(codec).strip() if has_codec else None
            label = source_label
            if cls._is_null(label) and "original_spoof_det" not in normalized:
                label = spoof_label
            if cls._is_null(label) or not str(label).strip():
                label = None
            else:
                label = str(label).strip()

            label_lower = label.lower() if label is not None else None
            if label_lower not in (
                cls._ORIGINAL_LABELS | cls._RECONSTRUCTION_LABELS | {None}
            ):
                raise ValueError(f"Unsupported CodecFake source label {label!r}")

            original_spoof_labels.append(
                "bonafide"
                if label_lower in cls._ORIGINAL_LABELS
                else "spoof" if label_lower in cls._RECONSTRUCTION_LABELS else None
            )

            codec_says_original = codec_name == "genuine"
            codec_says_reconstruction = has_codec and not codec_says_original
            label_says_original = label_lower in cls._ORIGINAL_LABELS
            label_says_reconstruction = label_lower in cls._RECONSTRUCTION_LABELS

            if not cls._is_null(prior_flag):
                prior_flag = str(prior_flag).strip().upper()
                if prior_flag not in {"Y", "N"}:
                    raise ValueError(
                        f"Invalid neural_codec_resynth value {prior_flag!r}"
                    )
                is_resynth = prior_flag == "Y"
                if codec_says_original and is_resynth:
                    raise ValueError(
                        "CodecFake row marked resynthesized has codec='genuine'"
                    )
                if codec_says_reconstruction and not is_resynth:
                    raise ValueError(
                        "CodecFake row marked original has a reconstruction codec"
                    )
            elif codec_says_original:
                is_resynth = False
            elif codec_says_reconstruction:
                is_resynth = True
            elif label_says_original:
                raise ValueError(
                    "CodecFake original source label has no codec='genuine' metadata"
                )
            elif label_says_reconstruction:
                is_resynth = True
            else:
                raise ValueError(
                    "CodecFake row lacks enough label/codec metadata to identify "
                    "original versus resynthesized audio"
                )

            if label_says_original and is_resynth:
                raise ValueError(
                    f"Contradictory CodecFake metadata: source label {label!r} "
                    "indicates original audio but codec indicates reconstruction"
                )
            if label_says_reconstruction and not is_resynth:
                raise ValueError(
                    f"Contradictory CodecFake metadata: source label {label!r} "
                    "indicates reconstruction but codec is genuine"
                )
            codec_type = cls._codec_type(codec)
            if is_resynth and codec_type is None:
                codec_type = "unknown_codec"
            if is_resynth and codec_type == "unknown_codec":
                logging.warning(
                    "Unknown CodecFake reconstruction codec configuration %r; "
                    "using unknown_codec",
                    codec_name,
                )
            if not is_resynth:
                codec_type = None

            source_labels.append(label)
            labels.append("bonafide")
            resynth_flags.append("Y" if is_resynth else "N")
            codec_types.append(codec_type)

        normalized["original_label"] = source_labels
        normalized["original_spoof_det"] = original_spoof_labels
        normalized["spoof_det"] = labels
        normalized["neural_codec_resynth"] = resynth_flags
        normalized["neural_codec_type"] = codec_types
        if "spoof_access" in normalized:
            normalized["spoof_access"] = None
        if "spoof_method" in normalized:
            normalized["spoof_method"] = None
        return normalized

    @staticmethod
    def _class_info(values: pd.Series) -> ClassInfo:
        """Build a sorted class vocabulary from observed non-null values."""
        ids = sorted(values.dropna().astype(str).unique())
        return ClassInfo(pd.DataFrame({"id": ids}))

    def _prepare_from_meta(self, df_meta: pd.DataFrame) -> None:
        """
        Converts metadata into HyperDataset format (segments, recordings, class infos).

        Args:
            df_meta (pd.DataFrame): DataFrame with metadata extracted from HF.
        """
        df_meta = self._normalize_metadata(df_meta)
        df_meta = self._select_subset(df_meta)
        df_meta["speaker"] = "vctk-" + df_meta["speaker"].astype("string")
        df_meta["language"] = (
            df_meta["language"]
            .astype("string")
            .str.strip()
            .str.lower()
            .replace({"english": "eng"})
        )
        logging.info("making SegmentsSet")
        df_segs = df_meta.drop(
            columns=["storage_path", "sample_freq", "config", "split"],
            errors="ignore",
        )
        df_segs["subset"] = self.subset
        df_segs["dataset"] = self.dataset_name()
        df_segs["corpusid"] = self.dataset_name()
        df_segs["original_bandwidth"] = (
            pd.to_numeric(df_meta["sample_freq"], errors="raise") / 2
        )
        segments = SegmentSet(df_segs)

        logging.info("making RecordingSet")
        df_recs = df_meta[["id", "storage_path", "duration", "sample_freq"]].copy()
        if self.target_sample_freq is not None:
            df_recs["target_sample_freq"] = self.target_sample_freq
        df_recs["storage_path"] = df_recs["storage_path"].apply(
            lambda x: self.corpus_dir / x
        )
        recordings = RecordingSet(df_recs)

        logging.info("making ClassInfos")
        speakers = self._class_info(df_meta["speaker"])
        languages = self._class_info(df_meta["language"])
        codecs = self._class_info(df_meta["codec"])
        codec_resynth = self._class_info(df_meta["neural_codec_resynth"])
        codec_types = self._class_info(df_meta["neural_codec_type"])

        spoof_det = ClassInfo(pd.DataFrame({"id": ["bonafide", "spoof"]}))
        classes = {
            "speaker": speakers,
            "language": languages,
            "spoof_det": spoof_det,
            "codec": codecs,
            "neural_codec_resynth": codec_resynth,
            "neural_codec_type": codec_types,
        }
        if df_meta["original_spoof_det"].notna().any():
            classes["original_spoof_det"] = self._class_info(
                df_meta["original_spoof_det"]
            )

        logging.info("making dataset")
        classes.update(
            add_component_usage(
                segments,
                vocoder_default=segments["neural_codec_type"]
                .map(CODEC_VOCODER_USAGE)
                .where(segments["neural_codec_resynth"].eq("Y")),
                known_originals=segments["neural_codec_resynth"].eq("N"),
            )
        )
        dataset = HyperDataset(
            segments,
            classes=classes,
            recordings=recordings,
        )
        logging.info("saving dataset at %s", self.output_dir)
        dataset.save(self.output_dir)
        logging.info(
            "datasets containts %d segments, %d speakers %f hours",
            len(segments),
            len(speakers),
            segments["duration"].sum() / 3600,
        )
