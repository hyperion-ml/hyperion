"""Prepare the public ASVspoof 5 release using the asvspoof2024 interface.

Copyright 2024 Johns Hopkins University (Author: Jesus Villalba).
Apache 2.0 (http://www.apache.org/licenses/LICENSE-2.0).

Attack descriptions follow Tables 1--3 and Appendix A of
https://arxiv.org/html/2502.08857. Protocol fields follow the release README:
https://zenodo.org/records/14498691/files/README.txt.
"""

import csv
import glob
import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from jsonargparse import ArgumentParser
from scipy import sparse

from ..utils import (
    ClassInfo,
    EnrollmentMap,
    HyperDataset,
    RecordingSet,
    SegmentSet,
    SparseTrialKey,
    TrialKey,
)
from ..utils.misc import PathLike
from .data_prep import DataPrep
from .spoof_components import add_component_usage

# method, waveform-generation type, waveform model, acoustic system
_ATTACKS = {
    **{f"A{i:02}": ("TTS", "gan", "HiFi-GAN", "Glow-TTS") for i in range(1, 4)},
    **{f"A{i:02}": ("TTS", "gan", "HiFi-GAN", "Grad-TTS") for i in range(4, 7)},
    "A07": ("TTS", "gan", "HiFi-GAN", "FastPitch"),
    "A08": ("TTS", "gan", "HiFi-GAN", "VITS"),
    "A09": ("TTS", "gan", "HiFi-GAN", "ToucanTTS"),
    "A10": ("TTS", "gan", "HiFi-GAN v2", "ToucanTTS"),
    "A11": ("TTS", "diffusion", "WaveGrad", "Tacotron2"),
    "A12": (
        "TTS",
        "waveform_concatenation",
        "waveform_concatenation",
        "unit_selection",
    ),
    "A13": ("VC", "flow", "WaveGlow", "StarGAN-ZSVC"),
    "A14": ("TTS", "gan", "HiFi-GAN", "YourTTS"),
    "A15": ("VC", "autoregressive", "WaveNet", "CNN-VAE+CycleGAN"),
    "A16": ("VC", "gan", "HiFi-GAN", "in_house_ASR_based"),
    "A17": ("TTS", "gan", "HiFi-GAN", "ZMM-TTS"),
    "A19": ("TTS", "waveform_concatenation", "waveform_concatenation", "MaryTTS"),
    "A21": ("TTS", "gan", "BigVGAN", "ToucanTTS"),
    "A22": ("TTS", "gan", "BigVGAN", "ToucanTTS"),
    "A24": ("VC", "gan", "HiFi-GAN", "in_house_PPG_based"),
    "A25": ("VC", "gan", "HiFi-GAN", "DiffVC"),
    "A26": ("VC", "gan", "HiFi-GAN", "in_house_ASR_based"),
    "A28": ("TTS", "gan", "HiFi-GAN", "YourTTS"),
    "A29": ("TTS", "gan", "HiFi-GAN", "XTTS-v2"),
}
_ADVERSARIAL = {
    "A18": ("A17", "Malafide"),
    "A20": ("A12", "Malafide"),
    "A23": ("A09", "Malafide"),
    "A27": ("A26", "Malacopula"),
    "A30": ("A17", "Malafide+Malacopula"),
    "A31": ("A22", "Malacopula"),
    "A32": ("A25", "Malacopula"),
}


class ASVSpoof2024DataPrep(DataPrep):
    """Prepare labeled public-release ASVspoof 5 data and SASV enrollments.

    Test selections contain Track 1 metadata and keys for both tracks.
    Enrollment selections produce a separate bundle and the ``enroll`` map.
    Codec processing preserves the underlying bona fide/spoof classification.

    Attributes:
        corpus_dir (Path): Root containing flac_T, flac_D, and flac_E_eval.
        output_dir (Path): Destination HyperDataset directory.
        subset (str): train, dev, eval, dev_enroll, or eval_enroll.
        protocol_dir (Path): Public protocol directory.
        use_kaldi_ids (bool): Prefix recording IDs with the actual speaker ID.
        target_sample_freq (Optional[int]): Optional downstream sampling rate.
        num_threads (int): Number of audio inspection workers.
        spoof_access (str): Logical access label for TTS/VC attacks.
    """

    _SUBSETS = ("train", "dev", "eval", "dev_enroll", "eval_enroll")
    _CODEC_PREFIX = "asvspoof2024-"
    _COLUMNS = (
        "asvspoof_speaker",
        "file",
        "gender",
        "codec",
        "codec_quality",
        "codec_seed",
        "attack_adapt_condition",
        "spoof_system",
        "spoof_det",
        "reserved",
    )
    _KNOWN_BAD = {"D_0000402781"}

    def __init__(
        self,
        corpus_dir: PathLike,
        subset: str,
        output_dir: PathLike,
        use_kaldi_ids: bool = False,
        target_sample_freq: Optional[int] = None,
        num_threads: int = 10,
        protocol_dir: Optional[PathLike] = None,
    ) -> None:
        """Initialize public-release preparation.

        Args:
            corpus_dir: Root containing the extracted audio directories.
            subset: Test/training partition or separate enrollment selection.
            output_dir: Destination for prepared metadata.
            use_kaldi_ids: Prefix recording IDs with actual speaker IDs.
            target_sample_freq: Optional downstream resampling target.
            num_threads: Number of audio inspection workers.
            protocol_dir: Protocol location; defaults to ASVspoof5_protocols
                beneath the corpus root.
        """
        if subset not in self._SUBSETS:
            raise ValueError(
                f"subset must be one of {self._SUBSETS}; progress protocols are obsolete"
            )
        if num_threads < 1:
            raise ValueError("num_threads must be at least 1")
        super().__init__(
            corpus_dir, output_dir, use_kaldi_ids, target_sample_freq, num_threads
        )
        self.subset = subset
        self.protocol_dir = (
            Path(protocol_dir)
            if protocol_dir is not None
            else self.corpus_dir / "ASVspoof5_protocols"
        )
        self.spoof_access = "LA"

    @staticmethod
    def dataset_name() -> str:
        """Return the retained CLI identifier."""
        return "asvspoof2024"

    @staticmethod
    def add_class_args(parser: ArgumentParser) -> None:
        """Add public-release preparation arguments.

        Args:
            parser: Parser to extend.
        """
        DataPrep.add_class_args(parser)
        parser.add_argument(
            "--subset", required=True, choices=ASVSpoof2024DataPrep._SUBSETS
        )
        parser.add_argument(
            "--protocol-dir",
            type=Path,
            default=None,
            help="Public protocols; defaults to corpus-dir/ASVspoof5_protocols.",
        )

    @staticmethod
    def _read_fields(path: Path, columns: Tuple[str, ...]) -> pd.DataFrame:
        """Read whitespace-separated, headerless protocols with exact width.

        Args:
            path: Required protocol file.
            columns: Expected fields in source order.

        Returns:
            String-valued protocol frame, retaining literal dash markers.
        """
        if not path.is_file():
            raise FileNotFoundError(f"ASVspoof 5 protocol not found: {path}")
        try:
            frame = pd.read_csv(
                path,
                sep=r"\s+",
                header=None,
                dtype=str,
                keep_default_na=False,
                encoding="utf-8-sig",
            )
        except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
            raise ValueError(f"Invalid or empty ASVspoof 5 protocol: {path}") from exc
        if frame.shape[1] != len(columns) or frame.empty or frame.eq("").any().any():
            raise ValueError(f"{path}: expected {len(columns)} nonempty fields per row")
        frame.columns = list(columns)
        return frame

    @staticmethod
    def _check_ids(values: pd.Series, pattern: str, path: Path) -> None:
        """Reject unsafe or malformed source identifiers.

        Args:
            values: Identifier column.
            pattern: Full-match identifier pattern.
            path: Protocol for diagnostics.
        """
        invalid = ~values.str.fullmatch(pattern)
        if invalid.any():
            raise ValueError(
                f"{path}: invalid IDs: {values.loc[invalid].head(5).tolist()}"
            )

    @staticmethod
    def _codec_id(value: str) -> str:
        """Normalize codec IDs such as C1 and C01 to C01.

        Args:
            value: Codec ID from either configuration table or protocol.

        Returns:
            Canonical codec ID.
        """
        if not re.fullmatch(r"C\d{1,2}", value):
            raise ValueError(f"Invalid ASVspoof codec ID: {value!r}")
        return f"C{int(value[1:]):02}"

    def _read_codecs(self) -> pd.DataFrame:
        """Parse both codec tables, retaining ambiguous C07 quality pairs.

        Returns:
            One configuration row per codec/quality, indexed by codec_config.
        """
        path = self.protocol_dir / "ASVspoof5.codec.config.csv"
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = [[field.strip() for field in row] for row in csv.reader(stream)]
        if not rows or rows[0] != ["ID", "CODEC", "CODEC_Q", "Bitrate(kbps)"]:
            raise ValueError(f"{path}: invalid codec table header")
        configs = []
        combinations = []
        in_combinations = False
        seen = set()
        for line_number, row in enumerate(rows[1:], 2):
            if not row or not any(row):
                continue
            if row[0] == "C7 CODEC_Q":
                if in_combinations or row[1:3] != ["MP3 quality", "encodec quality"]:
                    raise ValueError(f"{path}:{line_number}: invalid C07 table header")
                in_combinations = True
                continue
            try:
                if in_combinations:
                    if len(row) != 4 or row[3]:
                        raise ValueError("expected three C07 quality fields")
                    quality, mp3, encodec = map(int, row[:3])
                    if not all(1 <= x <= 5 for x in (quality, mp3, encodec)):
                        raise ValueError("C07 qualities must lie in 1..5")
                    combinations.append((quality, mp3, encodec))
                    continue
                if len(row) != 4:
                    raise ValueError("expected four codec fields")
                codec, raw_name, quality, bitrate = row
                codec = self._codec_id(codec)
                quality = int(quality)
                limit = 8 if codec == "C11" else 5
                if (
                    not 1 <= int(codec[1:]) <= 11
                    or not 1 <= quality <= limit
                    or not raw_name
                ):
                    raise ValueError("unsupported codec or quality")
                config = f"{codec}-q{quality}"
                if config in seen:
                    raise ValueError(f"duplicate codec configuration {config}")
                seen.add(config)
                lower = upper = np.nan
                if bitrate not in ("-", "See combination below"):
                    parts = bitrate.split("-")
                    if len(parts) not in (1, 2):
                        raise ValueError("invalid bitrate range")
                    lower, upper = float(parts[0]), float(parts[-1])
                    if lower <= 0 or upper < lower:
                        raise ValueError("invalid bitrate bounds")
                configs.append(
                    {
                        "codec_config": config,
                        "codec": codec,
                        "codec_quality": quality,
                        "codec_name_raw": raw_name,
                        "codec_name": raw_name.replace("arm_", "amr_"),
                        "codec_bitrate_min_kbps": lower,
                        "codec_bitrate_max_kbps": upper,
                        "codec_bitrate_description": (
                            None if bitrate == "-" else bitrate
                        ),
                    }
                )
            except ValueError as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
        if not configs:
            raise ValueError(f"{path}: empty codec configuration table")
        if len({(mp3, enc) for _, mp3, enc in combinations}) != len(combinations):
            raise ValueError(f"{path}: duplicate C07 component quality pairs")
        result = pd.DataFrame(configs).set_index("codec_config", drop=False)
        result["codec_component_quality_candidates"] = None
        for config in result.loc[result.codec.eq("C07")].itertuples(index=False):
            pairs = sorted(
                [mp3, enc] for q, mp3, enc in combinations if q == config.codec_quality
            )
            if not pairs:
                raise ValueError(
                    f"{path}: no component quality pairs for " f"{config.codec_config}"
                )
            for mp3, enc in pairs:
                if f"C05-q{mp3}" not in seen or f"C04-q{enc}" not in seen:
                    raise ValueError(
                        f"{path}: C07 references an undefined component quality"
                    )
            result.at[config.codec_config, "codec_component_quality_candidates"] = (
                json.dumps(pairs)
            )
        return result

    def _get_metadata(self) -> pd.DataFrame:
        """Read and enrich Track 1 metadata, including direct codec fields.

        Returns:
            Validated full protocol metadata indexed by source basename.
            Audio existence filtering is performed separately.
        """
        split = self.subset.removesuffix("_enroll")
        filename = (
            "ASVspoof5.train.tsv"
            if split == "train"
            else f"ASVspoof5.{split}.track_1.tsv"
        )
        path = self.protocol_dir / filename
        frame = self._read_fields(path, self._COLUMNS)
        prefix = {"train": "T", "dev": "D", "eval": "E"}[split]
        self._check_ids(frame.file, rf"{prefix}_\d+", path)
        self._check_ids(frame.asvspoof_speaker, rf"{prefix}_\d+", path)
        if frame.file.duplicated().any():
            raise ValueError(f"{path}: duplicate recording basenames")
        if (
            not frame.gender.isin(["F", "M"]).all()
            or not frame.spoof_det.isin(["spoof", "bonafide"]).all()
        ):
            raise ValueError(f"{path}: invalid gender or binary label")
        if not frame.reserved.eq("-").all():
            raise ValueError(f"{path}: reserved field is populated; unsupported schema")
        spoof = frame.spoof_det.eq("spoof")
        if not frame.loc[~spoof, "spoof_system"].eq("bonafide").all():
            raise ValueError(f"{path}: inconsistent bonafide attack labels")
        attacks = set(_ATTACKS) | set(_ADVERSARIAL)
        if not frame.loc[spoof, "spoof_system"].isin(attacks).all():
            raise ValueError(f"{path}: unknown spoof system")
        if (
            not frame.loc[spoof, "attack_adapt_condition"]
            .isin(["AC1", "AC2", "AC3"])
            .all()
            or not frame.loc[~spoof, "attack_adapt_condition"].eq("-").all()
        ):
            raise ValueError(f"{path}: inconsistent adaptation condition")
        frame = frame.set_index("file", drop=False)
        spoof = frame.spoof_det.eq("spoof")
        coded = ~frame.codec.eq("-")
        frame.loc[coded, "codec"] = frame.loc[coded, "codec"].map(self._codec_id)
        if (
            not frame.loc[~coded, "codec_quality"].isin(["-", "0"]).all()
            or not frame.loc[~coded, "codec_seed"].eq("-").all()
        ):
            raise ValueError(f"{path}: codec metadata on an uncompressed recording")
        references = frame.loc[coded, "codec_seed"]
        if not references.isin(frame.index).all():
            raise ValueError(f"{path}: codec_seed references unknown recordings")
        source = frame.loc[references].reset_index(drop=True)
        processed = frame.loc[coded].reset_index(drop=True)
        if not source.codec.eq("-").all() or any(
            not source[column].equals(processed[column])
            for column in (
                "asvspoof_speaker",
                "gender",
                "spoof_system",
                "spoof_det",
                "attack_adapt_condition",
            )
        ):
            raise ValueError(
                f"{path}: codec_seed does not identify a matching uncompressed recording"
            )
        configs = self._read_codecs()
        quality = pd.to_numeric(frame.loc[coded, "codec_quality"], errors="coerce")
        if quality.isna().any() or not quality.mod(1).eq(0).all():
            raise ValueError(f"{path}: invalid codec quality")
        frame["codec_config"] = pd.NA
        frame.loc[coded, "codec_config"] = (
            frame.loc[coded, "codec"] + "-q" + quality.astype(int).astype(str)
        )
        if not frame.loc[coded, "codec_config"].isin(configs.index).all():
            raise ValueError(f"{path}: undefined codec/quality configuration")
        for column in configs.columns.difference(
            ["codec_config", "codec", "codec_quality"]
        ):
            frame[column] = frame.codec_config.map(configs[column])
        frame["codec_quality"] = pd.to_numeric(
            frame.codec_quality.replace("-", pd.NA), errors="raise"
        ).astype("Int64")
        frame.loc[~coded, "codec_quality"] = pd.NA
        frame.loc[~coded, "codec"] = pd.NA
        frame["codec_seed"] = frame.codec_seed.replace("-", pd.NA)
        frame["attack_adapt_condition"] = frame.attack_adapt_condition.replace(
            "-", pd.NA
        )
        frame["original_bandwidth"] = np.where(
            frame.codec.isin(["C08", "C09", "C10", "C11"]), 4000, 8000
        )
        frame["neural_codec_resynth"] = np.where(
            frame.codec.isin(["C04", "C07"]), "Y", "N"
        )
        frame["neural_codec_type"] = pd.NA
        frame.loc[frame.neural_codec_resynth.eq("Y"), "neural_codec_type"] = "EnCodec"
        frame["vocoder_resynth"] = "N"
        for column in (
            "vocoder",
            "spoof_method",
            "spoof_access",
            "waveform_generator_type",
            "vocoder_model",
            "acoustic_system",
            "base_spoof_system",
            "adversarial_method",
        ):
            frame[column] = pd.NA
        for attack in sorted(frame.loc[spoof, "spoof_system"].unique()):
            base, adversarial = _ADVERSARIAL.get(attack, (attack, None))
            method, category, waveform, acoustic = _ATTACKS[base]
            mask = frame.spoof_system.eq(attack)
            frame.loc[
                mask,
                [
                    "spoof_method",
                    "spoof_access",
                    "waveform_generator_type",
                    "vocoder_model",
                    "acoustic_system",
                ],
            ] = [method, "LA", category, waveform, acoustic]
            if waveform != "waveform_concatenation":
                frame.loc[mask, "vocoder"] = (
                    "HiFi-GAN-v2" if waveform == "HiFi-GAN v2" else waveform
                )
            if adversarial:
                frame.loc[mask, ["base_spoof_system", "adversarial_method"]] = [
                    base,
                    adversarial,
                ]
        frame.loc[~spoof, "spoof_system"] = pd.NA
        for column in ("spoof_system", "base_spoof_system"):
            frame[column] = frame[column].map(
                lambda value: ("asvspoof2024-" + value if pd.notna(value) else value)
            )
        frame["asvspoof_speaker"] = "ASVSpoof2024-" + frame.asvspoof_speaker
        frame["gender"] = frame.gender.str.lower()
        frame["language"] = "eng"
        frame["dataset"] = self.dataset_name()
        frame["corpusid"] = self.dataset_name()
        for column in ("codec", "codec_config"):
            frame[column] = frame[column].map(
                lambda value: (self._CODEC_PREFIX + value if pd.notna(value) else value)
            )
        return frame.drop(columns="reserved")

    def _read_enrollments(self, metadata: pd.DataFrame) -> pd.DataFrame:
        """Read enrollment assignments and derive speaker metadata.

        Args:
            metadata: Full Track 1 metadata for the corresponding split.

        Returns:
            One enrollment recording per row with raw model IDs.
        """
        split = self.subset.removesuffix("_enroll")
        path = self.protocol_dir / f"ASVspoof5.{split}.track_2.enroll.tsv"
        source = self._read_fields(path, ("modelid", "files"))
        prefix = "D" if split == "dev" else "E"
        self._check_ids(source.modelid, rf"{prefix}_\d+", path)
        if source.modelid.duplicated().any():
            raise ValueError(f"{path}: duplicate enrollment model")
        source["file"] = source.files.str.split(",")
        frame = source.explode("file").drop(columns="files").reset_index(drop=True)
        self._check_ids(frame.file, rf"{prefix}_A\d+", path)
        if frame.file.duplicated().any():
            raise ValueError(
                f"{path}: enrollment recording is repeated or assigned to multiple models"
            )
        frame["asvspoof_speaker"] = "ASVSpoof2024-" + frame.modelid
        gender_counts = metadata.groupby("asvspoof_speaker").gender.nunique()
        if gender_counts.gt(1).any():
            raise ValueError("Conflicting speaker genders in Track 1 metadata")
        genders = metadata.groupby("asvspoof_speaker").gender.first()
        frame["gender"] = frame.asvspoof_speaker.map(genders)
        if frame.gender.isna().any():
            raise ValueError(f"{path}: enrollment speaker absent from Track 1 metadata")
        return frame

    def _make_ids(self, metadata: pd.DataFrame, enrollment: bool = False) -> pd.Series:
        """Construct IDs shared by manifests, trials, and enrollments.

        Args:
            metadata: Metadata with file and actual-speaker fields.
            enrollment: Whether to retain the historic enrollment prefix.

        Returns:
            Recording IDs aligned with metadata rows.
        """
        if self.use_kaldi_ids:
            return metadata.asvspoof_speaker + "-" + metadata.file
        if enrollment:
            return "ASVSpoof2024-" + metadata.file
        return metadata.file.copy()

    def _find_audio(self, metadata: pd.DataFrame) -> pd.DataFrame:
        """Locate selected FLACs and exclude missing and known bad recordings.

        Args:
            metadata: Validated metadata with source basenames.

        Returns:
            Usable metadata with absolute storage paths.
        """
        split = self.subset.removesuffix("_enroll")
        directory = (
            self.corpus_dir
            / {"train": "flac_T", "dev": "flac_D", "eval": "flac_E_eval"}[split]
        )
        if not directory.is_dir():
            raise FileNotFoundError(f"Audio directory not found: {directory}")
        wanted = set(metadata.file) - self._KNOWN_BAD
        paths = {}
        # glob also follows symlinked subdirectories in corpus installations.
        for filename in glob.iglob(str(directory / "**" / "*.flac"), recursive=True):
            path = Path(filename)
            if path.stem not in wanted:
                continue
            if path.stem in paths:
                raise ValueError(f"Duplicate audio basename: {path.stem}")
            if path.is_file():
                paths[path.stem] = str(path.resolve())
        retained = metadata.file.isin(paths)
        removed = metadata.loc[~retained, "file"]
        if len(removed):
            logging.warning(
                "Skipping %d missing/known bad recordings; examples: %s",
                len(removed),
                removed.head(5).tolist(),
            )
        frame = metadata.loc[retained].copy()
        if frame.empty:
            raise ValueError(f"No usable ASVspoof 5 recordings for {self.subset}")
        frame["storage_path"] = frame.file.map(paths)
        frame["id"] = self._make_ids(frame, self.subset.endswith("_enroll"))
        if frame.id.duplicated().any():
            raise ValueError("Duplicate generated ASVspoof recording IDs")
        return frame.reset_index(drop=True)

    def _make_sv_key(
        self, metadata: pd.DataFrame, retained: pd.DataFrame
    ) -> SparseTrialKey:
        """Build a sparse three-label SASV key from the new five-field protocol.

        Args:
            metadata: Full unfiltered Track 1 metadata.
            retained: Test recordings retained after audio filtering.

        Returns:
            Sparse key with separate target, nontarget, and spoof masks.
        """
        path = self.protocol_dir / f"ASVspoof5.{self.subset}.track_2.trial.tsv"
        frame = self._read_fields(
            path, ("modelid", "file", "target_gender", "attack", "targettype")
        )
        if frame.duplicated(["modelid", "file"]).any():
            raise ValueError(f"{path}: duplicate SASV trial")
        if (
            not frame.file.isin(metadata.index).all()
            or not frame.targettype.isin(["target", "nontarget", "spoof"]).all()
        ):
            raise ValueError(f"{path}: unknown test recording or trial label")
        enrollments = self._read_enrollments(metadata)
        genders = enrollments.groupby("modelid").gender.first()
        if (
            not frame.modelid.isin(genders.index).all()
            or not frame.target_gender.str.lower().eq(frame.modelid.map(genders)).all()
        ):
            raise ValueError(
                f"{path}: unknown enrollment model or conflicting target gender"
            )
        actual = metadata.loc[frame.file].reset_index(drop=True)
        expected_attack = actual.spoof_system.str.removeprefix("asvspoof2024-").fillna(
            "bonafide"
        )
        claimed = "ASVSpoof2024-" + frame.modelid
        if (
            not frame.attack.eq(expected_attack).all()
            or not frame.targettype.eq("spoof").eq(actual.spoof_det.eq("spoof")).all()
        ):
            raise ValueError(
                f"{path}: trial attack/binary labels disagree with Track 1"
            )
        target = frame.targettype.eq("target")
        non = frame.targettype.eq("nontarget")
        if (
            not actual.loc[target, "asvspoof_speaker"].eq(claimed.loc[target]).all()
            or actual.loc[non, "asvspoof_speaker"].eq(claimed.loc[non]).any()
        ):
            raise ValueError(f"{path}: target/nontarget speaker disagreement")
        segment_ids = retained.set_index("file").id
        keep = frame.file.isin(segment_ids.index)
        if not keep.all():
            logging.warning(
                "Removing %d SASV trials for excluded audio", int((~keep).sum())
            )
        frame = frame.loc[keep].copy()
        if frame.empty:
            raise ValueError("No SASV trials remain after audio filtering")
        frame["segmentid"] = frame.file.map(segment_ids)
        models = sorted(frame.modelid.unique())
        segments = sorted(frame.segmentid.unique())
        mi = pd.Index(models).get_indexer(frame.modelid)
        si = pd.Index(segments).get_indexer(frame.segmentid)
        masks = []
        for label in ("target", "nontarget", "spoof"):
            selected = frame.targettype.eq(label).to_numpy()
            masks.append(
                sparse.csr_matrix(
                    (np.ones(selected.sum(), dtype=bool), (mi[selected], si[selected])),
                    shape=(len(models), len(segments)),
                )
            )
        return SparseTrialKey(models, segments, *masks)

    def _classes(self, segments: SegmentSet) -> Dict[str, ClassInfo]:
        """Create deterministic class tables and codec configuration descriptions.

        Args:
            segments: Final segment manifest.

        Returns:
            Class vocabularies indexed by their segment column names.
        """
        result = {"spoof_det": ClassInfo(pd.DataFrame({"id": ["bonafide", "spoof"]}))}
        for column in (
            "asvspoof_speaker",
            "gender",
            "language",
            "spoof_access",
            "spoof_system",
            "spoof_method",
            "waveform_generator_type",
            "vocoder_model",
            "vocoder",
            "acoustic_system",
            "adversarial_method",
            "attack_adapt_condition",
            "vocoder_resynth",
            "neural_codec_resynth",
            "neural_codec_type",
        ):
            if column not in segments:
                continue
            labels = sorted(segments[column].dropna().unique())
            if labels:
                result[column] = ClassInfo(pd.DataFrame({"id": labels}))
        if "codec" in segments:
            configs = self._read_codecs()
            codec_configs = sorted(
                value.removeprefix(self._CODEC_PREFIX)
                for value in segments.codec_config.dropna().unique()
            )
            selected = configs.loc[codec_configs].copy()
            selected["codec_config"] = self._CODEC_PREFIX + selected.codec_config
            selected["codec"] = self._CODEC_PREFIX + selected.codec
            result["codec_config"] = ClassInfo(
                selected.rename(columns={"codec_config": "id"}).reset_index(drop=True)
            )
            codecs = sorted(segments.codec.dropna().unique())
            names = configs.drop_duplicates("codec").set_index("codec").codec_name
            codec_ids = [value.removeprefix(self._CODEC_PREFIX) for value in codecs]
            result["codec"] = ClassInfo(
                pd.DataFrame(
                    {
                        "id": codecs,
                        "codec_name": [
                            "calling_pipeline" if codec == "C11" else names[codec]
                            for codec in codec_ids
                        ],
                        "original_bandwidth": [
                            4000 if int(codec[1:]) >= 8 else 8000 for codec in codec_ids
                        ],
                    }
                )
            )
        return result

    def _prepare(self) -> None:
        """Save the selected labeled test/training or enrollment bundle."""
        metadata = self._get_metadata()
        is_enrollment = self.subset.endswith("_enroll")
        if is_enrollment:
            enrollments = self._read_enrollments(metadata)
            frame = self._find_audio(enrollments)
            missing_models = set(enrollments.modelid) - set(frame.modelid)
            if missing_models:
                raise ValueError(
                    f"Enrollment models have no usable audio: {sorted(missing_models)[:5]}"
                )
            for column in metadata.columns:
                if column not in frame:
                    frame[column] = pd.NA
            frame["spoof_det"] = "bonafide"
            frame["language"] = "eng"
            frame["dataset"] = self.dataset_name()
            frame["corpusid"] = self.dataset_name()
            frame["original_bandwidth"] = 8000
            frame["vocoder_resynth"] = "N"
            frame["neural_codec_resynth"] = "N"
        else:
            frame = self._find_audio(metadata)
        recordings = RecordingSet(frame[["id", "storage_path"]].copy())
        recordings.sort()
        chunks = [
            part
            for part in np.array_split(
                recordings.index.to_numpy(), min(self.num_threads, len(recordings))
            )
            if len(part)
        ]
        with ThreadPoolExecutor(max_workers=len(chunks)) as pool:
            futures = [
                pool.submit(
                    RecordingSet._get_durations,
                    RecordingSet(recordings.df.loc[part].reset_index(drop=True)),
                    1,
                    1,
                )
                for part in chunks
            ]
            inspected = {}
            for future in futures:
                ids, rates, durations = future.result()
                inspected.update(zip(ids, zip(rates, durations)))
        recordings["sample_freq"] = [inspected[key][0] for key in recordings.index]
        recordings["duration"] = [inspected[key][1] for key in recordings.index]
        if recordings.duration.le(0).any():
            raise ValueError("ASVspoof recordings must have positive durations")
        if self.target_sample_freq is not None:
            recordings["target_sample_freq"] = self.target_sample_freq
        ordered = frame.set_index("id").loc[recordings.index].reset_index()
        ordered["duration"] = recordings["duration"].to_numpy()
        columns = ["id"] + [
            column
            for column in ordered
            if column not in ("id", "file", "storage_path", "modelid")
        ]
        segment_data = ordered[columns].dropna(axis="columns", how="all")
        segments = SegmentSet(segment_data.copy())
        segments.sort()
        trials = {}
        enrollment_maps = {}
        if is_enrollment:
            enrollment_maps["enroll"] = EnrollmentMap(
                frame[["modelid", "id"]].rename(columns={"id": "segmentid"})
            )
        elif self.subset in ("dev", "eval"):
            tar = segments.spoof_det.eq("bonafide").to_numpy()[None, :]
            trials["trials_track1"] = TrialKey(
                ["bonafide"], segments.index.to_numpy(), tar, ~tar
            )
            trials["trials_track2"] = self._make_sv_key(metadata, frame)
        classes = self._classes(segments)
        classes.update(
            add_component_usage(
                segments,
                vocoder_default=pd.Series("N", index=segments.index).where(
                    segments["spoof_det"].eq("bonafide")
                    | segments.df.get(
                        "waveform_generator_type",
                        pd.Series(pd.NA, index=segments.index),
                    ).eq("waveform_concatenation")
                ),
                neural_codec_default="N",
            )
        )
        HyperDataset(
            segments=segments,
            recordings=recordings,
            classes=classes,
            enrollments=enrollment_maps,
            trials=trials,
            sparse_trials=True,
        ).save(self.output_dir)
        logging.info(
            "Prepared ASVspoof 5 %s: %d recordings, labels=%s",
            self.subset,
            len(segments),
            segments.df.spoof_det.value_counts().to_dict(),
        )
