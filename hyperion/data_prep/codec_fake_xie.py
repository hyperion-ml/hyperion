"""Data preparation for the Xie et al. CodecFake releases."""

import hashlib
import logging
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import quote

import numpy as np
import pandas as pd
import soundfile as sf
from jsonargparse import ActionYesNo, ArgumentParser

from ..utils import ClassInfo, HyperDataset, RecordingSet, SegmentSet, TrialKey
from ..utils.misc import PathLike
from .data_prep import DataPrep
from .spoof_components import CODEC_VOCODER_USAGE, add_component_usage


class CodecFakeXieDataPrep(DataPrep):
    """Prepare an extracted Xie et al. CodecFake corpus as a HyperDataset.

    The corpus is referenced in place. Protocol labels are retained in
    ``original_label``; codec reconstructions are bona fide for speech spoof
    detection and are labeled separately by ``neural_codec_resynth``.

    Attributes:
        corpus_dir (Path): Root of an extracted CodecFake Xie corpus.
        output_dir (Path): Destination for the HyperDataset bundle.
        subset (str): Requested corpus subset or evaluation condition.
        use_kaldi_ids (bool): Prefix IDs with established speaker identities.
        target_sample_freq (Optional[int]): Optional downstream sample rate.
        num_threads (int): Workers used to inspect audio files.
        a3_fake_only (bool): Allow A3 preparation when supplied bona fide files
            are absent; such output has no complete binary protocol key.
        a3_bonafide_dir (Optional[Path]): Optional directory of supplied A3
            bona fide AudioCaps recordings.
    """

    _SUBSETS = (
        "train",
        "dev",
        "eval",
        "eval_resynth",
        "eval_tts",
        "a3",
        "all",
    )
    _CODECS = {
        "F01": "SoundStream",
        "F02": "SpeechTokenizer",
        "F03": "FunCodec",
        "F04": "EnCodec",
        "F05": "AudioDec",
        # F06 is described as AcademiCodec with group-residual VQ and cites
        # the HiFi-Codec paper; the exact checkpoint is not specified.
        "F06": "HiFi-Codec",
        "F07": "DAC",
    }
    _CONDITIONS = tuple([f"C{i}" for i in range(1, 8)] + ["A1", "A2"])

    def __init__(
        self,
        corpus_dir: PathLike,
        output_dir: PathLike,
        subset: str = "all",
        use_kaldi_ids: bool = False,
        target_sample_freq: Optional[int] = None,
        num_threads: int = 10,
        a3_fake_only: bool = False,
        a3_bonafide_dir: Optional[PathLike] = None,
    ) -> None:
        """Initialize subset selection and dataset-specific options.

        Args:
            corpus_dir: Extracted CodecFake Xie corpus root.
            output_dir: HyperDataset output directory.
            subset: One of the supported split/evaluation selections.
            use_kaldi_ids: Prefix recording IDs with known speaker IDs.
            target_sample_freq: Optional downstream resampling target.
            num_threads: Number of workers used for audio inspection.
            a3_fake_only: Permit preparing available A3 generated sounds alone.
            a3_bonafide_dir: Optional directory containing omitted A3 bonafide
                recordings.
        """
        if subset not in self._SUBSETS:
            raise ValueError(f"subset must be one of {self._SUBSETS}, got {subset!r}")
        if num_threads < 1:
            raise ValueError("num_threads must be at least 1")
        self.a3_fake_only = a3_fake_only
        self.a3_bonafide_dir = (
            Path(a3_bonafide_dir) if a3_bonafide_dir is not None else None
        )
        self.subset = subset
        super().__init__(
            corpus_dir,
            output_dir,
            use_kaldi_ids,
            target_sample_freq,
            num_threads,
        )

    @staticmethod
    def dataset_name() -> str:
        """Return the registered CLI dataset name."""
        return "codec_fake_xie"

    @staticmethod
    def add_class_args(parser: ArgumentParser) -> None:
        """Add common and CodecFake Xie-specific command-line arguments.

        Args:
            parser: Parser to extend.
        """
        DataPrep.add_class_args(parser)
        parser.add_argument(
            "--subset",
            choices=CodecFakeXieDataPrep._SUBSETS,
            default="all",
            help="Train/dev, merged speech evaluation, one evaluation task, or A3.",
        )
        parser.add_argument(
            "--a3-fake-only",
            default=False,
            action=ActionYesNo,
            help="Allow A3 preparation from generated sounds when bonafide files are absent.",
        )
        parser.add_argument(
            "--a3-bonafide-dir",
            default=None,
            help="Optional directory containing the missing A3 genuine AudioCaps files.",
        )

    @staticmethod
    def _read_protocol(path: Path, protocol: str) -> List[Dict[str, str]]:
        """Parse the three-field official protocol and reject invalid rows.

        Args:
            path: Protocol text file.
            protocol: Protocol name used in error messages.

        Returns:
            Parsed protocol entries in source order.
        """
        if not path.is_file():
            raise FileNotFoundError(
                f"Required CodecFake Xie protocol is missing: {path}"
            )
        rows: List[Dict[str, str]] = []
        seen: Dict[str, Tuple[str, str]] = {}
        with path.open(encoding="utf-8-sig") as stream:
            for line_no, line in enumerate(stream, 1):
                fields = line.split()
                if not fields:
                    continue
                if len(fields) != 3:
                    raise ValueError(
                        f"{path}:{line_no}: expected filename, label, and system/category; "
                        f"got {len(fields)} fields"
                    )
                filename, label, system = fields
                if (
                    Path(filename).name != filename
                    or Path(filename).suffix.lower() != ".wav"
                ):
                    raise ValueError(
                        f"{path}:{line_no}: invalid audio filename {filename!r}"
                    )
                if label not in {"real", "fake"}:
                    raise ValueError(f"{path}:{line_no}: unknown label {label!r}")
                value = (label, system)
                if filename in seen:
                    previous = seen[filename]
                    kind = "contradictory" if previous != value else "duplicate"
                    raise ValueError(
                        f"{path}:{line_no}: {kind} protocol entry for {filename!r} "
                        f"({previous} then {value})"
                    )
                seen[filename] = value
                rows.append(
                    {
                        "filename": filename,
                        "original_label": label,
                        "system_code": system,
                        "protocol": protocol,
                    }
                )
        if not rows:
            raise ValueError(f"CodecFake Xie protocol is empty: {path}")
        return rows

    def _protocol_path(self, protocol: str) -> Path:
        return self.corpus_dir / "label" / f"{protocol}.txt"

    def _audio_path(self, protocol: str, filename: str) -> Path:
        """Find a protocol file in flat or documented nested extraction layouts."""
        if protocol == "A3":
            roots = [
                self.corpus_dir / "A3_fake",
                self.corpus_dir / "test" / "A3_fake",
                self.corpus_dir / "A3",
                self.corpus_dir / "test" / "A3",
            ]
            if self.a3_bonafide_dir is not None:
                roots.insert(0, self.a3_bonafide_dir)
        else:
            roots = [self.corpus_dir / protocol, self.corpus_dir / "test" / protocol]
        candidates = [root / filename for root in roots]
        found = [path for path in candidates if path.is_file()]
        if len(found) > 1:
            canonical = {path.resolve() for path in found}
            if len(canonical) > 1:
                raise ValueError(
                    f"Ambiguous extracted audio for {protocol}/{filename}: {found}"
                )
        if found:
            return found[0]
        raise FileNotFoundError(
            f"Audio required by label/{protocol}.txt is missing: {filename}; "
            f"looked in {[str(root) for root in roots]}"
        )

    @staticmethod
    def _audio_hash(path: Path) -> str:
        """Hash a file to identify byte-identical copies of genuine audio."""
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _source_metadata(
        filename: str,
    ) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        """Infer known source corpus, utterance reference, and speaker ID."""
        stem = Path(filename).stem
        source_stem = re.sub(r"^(?:F0[1-7]|L[1-3])_", "", stem)
        vctk = re.fullmatch(r"p(\d+)_\d+", source_stem)
        if vctk:
            return "vctk", source_stem, f"vctk-p{vctk.group(1)}"
        if re.fullmatch(r"SSB\d{8}", source_stem):
            return "aishell3", source_stem, f"aishell3-{source_stem[:7]}"
        return None, source_stem, None

    @staticmethod
    def _quoted(value: str) -> str:
        return quote(value, safe="-_.")

    def _row_metadata(
        self, protocol: str, entry: Dict[str, str], path: Path, subset: str, seg_id: str
    ) -> Dict[str, object]:
        """Build normalized task labels and provenance for one protocol row."""
        filename = entry["filename"]
        original_label = entry["original_label"]
        code = entry["system_code"]
        condition = protocol
        codec: Optional[str] = None
        acoustic_system = {
            "A1": "VALL-E",
            "A2": "VALL-E X",
            "A3": "AudioGen",
        }.get(protocol)
        generated = original_label == "fake"
        if not generated:
            acoustic_system = None

        if protocol in {"train", "dev"} or protocol.startswith("C"):
            match = re.match(r"^(F0[1-7])_", filename)
            if generated:
                expected = protocol[-1] if protocol.startswith("C") else None
                if match is None or (
                    expected is not None and match.group(1) != f"F0{expected}"
                ):
                    raise ValueError(
                        f"{protocol}: generated filename {filename!r} conflicts with protocol"
                    )
                if protocol in {"train", "dev"} and match.group(1) == "F07":
                    raise ValueError(
                        f"{protocol}: F07 is reserved for the unseen C7 evaluation condition"
                    )
                if not code.isdigit() or int(code) != int(match.group(1)[-1]):
                    raise ValueError(
                        f"{protocol}: system code {code!r} conflicts with {filename!r}"
                    )
                codec = self._CODECS[match.group(1)]
            elif code != "0":
                raise ValueError(
                    f"{protocol}: genuine row {filename!r} has unexpected system {code!r}"
                )
            elif filename.startswith("F0"):
                raise ValueError(
                    f"{protocol}: genuine row {filename!r} has a generated filename prefix"
                )
        elif protocol in {"A1", "A2", "A3"}:
            expected_code = {"A1": "L1", "A2": "L2", "A3": "L3"}[protocol]
            if code != expected_code:
                raise ValueError(
                    f"{protocol}: {filename!r} has unexpected category {code!r}"
                )
            if (
                generated
                and not filename.startswith(expected_code + "_")
                and protocol != "A3"
            ):
                raise ValueError(
                    f"{protocol}: generated filename {filename!r} lacks {expected_code}_ prefix"
                )
            if (
                not generated
                and filename.startswith(expected_code + "_")
                and protocol != "A3"
            ):
                raise ValueError(
                    f"{protocol}: genuine row {filename!r} has a generated filename prefix"
                )
            if generated:
                codec = "EnCodec"

        corpusid, source_utt, speaker = self._source_metadata(filename)
        if protocol == "A3":
            corpusid, source_utt, speaker = "audiocaps", Path(filename).stem, None
            language = None
            spoof_method = "TTA" if generated else None
            spoof_access = None
            spoof_det = "spoof" if generated else "bonafide"
            resynth = "N"
        elif protocol in {"A1", "A2"} and generated:
            language = "eng" if corpusid == "vctk" else None
            speaker = None
            spoof_method = "TTS"
            spoof_access = "LA"
            spoof_det = "spoof"
            resynth = "N"
        elif protocol.startswith("C") and generated:
            language = (
                "eng"
                if corpusid == "vctk"
                else "cmn" if corpusid == "aishell3" else None
            )
            spoof_method = None
            spoof_access = None
            spoof_det = "bonafide"
            resynth = "Y"
        elif protocol in {"train", "dev"} and generated:
            language = (
                "eng"
                if corpusid == "vctk"
                else "cmn" if corpusid == "aishell3" else None
            )
            spoof_method = None
            spoof_access = None
            spoof_det = "bonafide"
            resynth = "Y"
        else:
            language = (
                "eng"
                if corpusid == "vctk"
                else "cmn" if corpusid == "aishell3" else None
            )
            spoof_method = None
            spoof_access = None
            spoof_det = "bonafide"
            resynth = "N"

        if self.use_kaldi_ids:
            if speaker is None:
                raise ValueError(
                    f"--use-kaldi-ids requires a known speaker; unavailable for {protocol}/{filename}"
                )
            seg_id = f"{speaker}-{seg_id}"

        return {
            "id": seg_id,
            "storage_path": str(path.resolve()),
            "subset": subset,
            "condition": condition,
            "dataset": self.dataset_name(),
            "corpusid": corpusid,
            "source_utterance_id": source_utt,
            "original_label": original_label,
            "original_spoof_det": "spoof" if generated else "bonafide",
            "spoof_det": spoof_det,
            "neural_codec_resynth": resynth,
            "neural_codec_type": codec,
            "original_bandwidth": None,
            "language": language,
            "speaker": speaker,
            "spoof_method": spoof_method,
            "spoof_access": spoof_access,
            "acoustic_system": acoustic_system,
            "source_system_code": code,
            "spoof_system": f"{self.dataset_name()}-{code}",
            "duration": None,
        }

    def _eval_rows(self) -> Tuple[List[Dict[str, object]], Dict[str, set]]:
        """Load evaluation protocols and deduplicate byte-identical genuine clips."""
        canonical: Dict[str, Dict[str, object]] = {}
        memberships: Dict[str, set] = {
            condition: set() for condition in self._CONDITIONS
        }
        rows: List[Dict[str, object]] = []
        for protocol in self._CONDITIONS:
            for entry in self._read_protocol(self._protocol_path(protocol), protocol):
                path = self._audio_path(protocol, entry["filename"])
                if entry["original_label"] == "real":
                    digest = self._audio_hash(path)
                    key = digest
                    if key not in canonical:
                        segment_id = (
                            f"{self.dataset_name()}-eval-original-"
                            f"{self._quoted(entry['filename'])}-{digest[:12]}"
                        )
                        canonical[key] = self._row_metadata(
                            protocol, entry, path, "eval", segment_id
                        )
                        canonical[key]["condition"] = "original"
                    row = canonical[key]
                    codes = set(row["source_system_code"].split("|"))
                    codes.add(entry["system_code"])
                    row["source_system_code"] = "|".join(sorted(codes))
                    row["spoof_system"] = "|".join(
                        f"{self.dataset_name()}-{value}" for value in sorted(codes)
                    )
                    memberships[protocol].add(row["id"])
                    continue
                segment_id = (
                    f"{self.dataset_name()}-eval-"
                    f"{protocol}-{self._quoted(entry['filename'])}"
                )
                rows.append(
                    self._row_metadata(protocol, entry, path, "eval", segment_id)
                )
        rows.extend(canonical.values())
        return rows, memberships

    def _split_rows(self, protocol: str) -> List[Dict[str, object]]:
        """Read an extracted train/dev protocol into normalized rows."""
        rows = []
        for entry in self._read_protocol(self._protocol_path(protocol), protocol):
            path = self._audio_path(protocol, entry["filename"])
            seg_id = (
                f"{self.dataset_name()}-{protocol}-"
                f"{self._quoted(entry['filename'])}"
            )
            rows.append(self._row_metadata(protocol, entry, path, protocol, seg_id))
        return rows

    @staticmethod
    def _make_key(frame: pd.DataFrame, mode: str) -> TrialKey:
        """Construct a one-model detection key over the selected rows."""
        frame = frame.sort_values("id", kind="stable")
        if mode == "spoof_det":
            targets = frame["spoof_det"].eq("bonafide").to_numpy()
            model_id = "bonafide"
        else:
            targets = frame["neural_codec_resynth"].eq("N").to_numpy()
            model_id = "non_resynth"
        tar = targets[np.newaxis, :]
        return TrialKey(
            model_set=[model_id],
            seg_set=frame["id"].to_numpy(),
            tar=tar,
            non=~tar,
        )

    @staticmethod
    def _class_info(frame: pd.DataFrame, column: str) -> Optional[ClassInfo]:
        values = sorted(frame[column].dropna().astype(str).unique())
        if not values:
            return None
        return ClassInfo(pd.DataFrame({"id": values}))

    def _prepare_a3(self) -> Tuple[List[Dict[str, object]], bool]:
        """Load A3; report the known missing genuine portion unless opted out."""
        entries = self._read_protocol(self._protocol_path("A3"), "A3")
        fake_count = 0
        missing_real: List[str] = []
        rows: List[Dict[str, object]] = []
        for entry in entries:
            try:
                path = self._audio_path("A3", entry["filename"])
            except FileNotFoundError:
                if entry["original_label"] == "real":
                    missing_real.append(entry["filename"])
                    continue
                raise
            seg_id = f"{self.dataset_name()}-a3-" f"{self._quoted(entry['filename'])}"
            rows.append(self._row_metadata("A3", entry, path, "a3", seg_id))
            fake_count += entry["original_label"] == "fake"
        if missing_real and not self.a3_fake_only:
            raise FileNotFoundError(
                f"A3 protocol lists {len(missing_real)} genuine AudioCaps files absent "
                "from the release. Supply --a3-bonafide-dir or explicitly use "
                "--a3-fake-only to prepare generated sounds only."
            )
        if missing_real:
            logging.warning(
                "Preparing incomplete A3 fake-only data: %d genuine files are missing; "
                "no complete binary evaluation key will be created",
                len(missing_real),
            )
        if not rows:
            raise ValueError("A3 selection contains no extracted audio")
        return rows, not missing_real and fake_count > 0

    def _prepare(self) -> None:
        """Build the selected HyperDataset from extracted audio and protocols."""
        if not self.corpus_dir.is_dir():
            raise FileNotFoundError(f"CodecFake Xie root not found: {self.corpus_dir}")
        if not (self.corpus_dir / "label").is_dir():
            raise FileNotFoundError(
                f"CodecFake Xie label directory missing under {self.corpus_dir}"
            )

        trials: Dict[str, TrialKey] = {}
        complete_a3 = False
        if self.subset == "train":
            rows = self._split_rows("train")
        elif self.subset == "dev":
            rows = self._split_rows("dev")
            frame = pd.DataFrame(rows)
            trials["trials_neural_codec_resynth_dev"] = self._make_key(frame, "resynth")
        elif self.subset in {"eval", "eval_resynth", "eval_tts", "all"}:
            eval_rows, memberships = self._eval_rows()
            conditions = {
                "eval": {"C1", "C2", "C3", "C4", "C5", "C6", "C7", "A1", "A2"},
                "eval_resynth": {"C1", "C2", "C3", "C4", "C5", "C6", "C7"},
                "eval_tts": {"A1", "A2"},
                "all": {"C1", "C2", "C3", "C4", "C5", "C6", "C7", "A1", "A2"},
            }[self.subset]
            rows = [
                row
                for row in eval_rows
                if row["condition"] == "original" or row["condition"] in conditions
            ]
            # Canonical genuine records share IDs across evaluation selections.
            selected_ids = {row["id"] for row in rows}
            for condition in sorted(conditions):
                if condition.startswith("C"):
                    condition_ids = sorted(memberships[condition] & selected_ids)
                    generated = [
                        row
                        for row in rows
                        if row["condition"] == condition
                        and row["neural_codec_resynth"] == "Y"
                    ]
                    ids = condition_ids + [row["id"] for row in generated]
                    condition_frame = pd.DataFrame(
                        [row for row in rows if row["id"] in set(ids)]
                    )
                    if not condition_frame.empty:
                        trials[f"trials_neural_codec_resynth_{condition}"] = (
                            self._make_key(condition_frame, "resynth")
                        )
                else:
                    condition_rows = [
                        row
                        for row in rows
                        if row["condition"] == condition
                        or row["id"] in memberships[condition]
                    ]
                    if condition_rows:
                        trials[f"trials_spoof_det_{condition}"] = self._make_key(
                            pd.DataFrame(condition_rows), "spoof_det"
                        )
            frame = pd.DataFrame(rows)
            if self.subset in {"eval", "all"}:
                trials["trials_spoof_det_eval"] = self._make_key(frame, "spoof_det")
                recon_frame = frame.loc[
                    frame.condition.eq("original") | frame.neural_codec_resynth.eq("Y")
                ]
                trials["trials_neural_codec_resynth_eval"] = self._make_key(
                    recon_frame, "resynth"
                )
            elif self.subset == "eval_resynth":
                trials["trials_neural_codec_resynth_eval"] = self._make_key(
                    frame, "resynth"
                )
            else:
                trials["trials_spoof_det_eval"] = self._make_key(frame, "spoof_det")
            if self.subset == "all":
                rows = self._split_rows("train") + self._split_rows("dev") + rows
                combined = pd.DataFrame(rows)
                dev_frame = combined.loc[combined.subset.eq("dev")]
                trials["trials_neural_codec_resynth_dev"] = self._make_key(
                    dev_frame, "resynth"
                )
        else:
            rows, complete_a3 = self._prepare_a3()
            if complete_a3:
                trials["trials_spoof_det_a3"] = self._make_key(
                    pd.DataFrame(rows), "spoof_det"
                )

        if not rows:
            raise ValueError(
                f"CodecFake Xie subset {self.subset!r} contains no recordings"
            )
        frame = pd.DataFrame(rows)
        duplicates = frame.loc[frame.id.duplicated(keep=False), "id"].unique().tolist()
        if duplicates:
            raise ValueError(f"Duplicate generated CodecFake Xie IDs: {duplicates[:5]}")

        rec_df = frame[["id", "storage_path"]].copy()
        recordings = RecordingSet(rec_df)
        try:
            recordings.get_durations(self.num_threads)
        except Exception as exc:
            for audio_path in frame["storage_path"]:
                try:
                    sf.info(audio_path)
                except Exception as file_exc:
                    raise RuntimeError(
                        f"Could not inspect CodecFake Xie audio file: {audio_path}"
                    ) from file_exc
            raise RuntimeError(
                "Failed to inspect one or more CodecFake Xie audio files"
            ) from exc
        recordings.sort()
        if self.target_sample_freq is not None:
            recordings["target_sample_freq"] = self.target_sample_freq
        frame = frame.set_index("id", drop=False)
        frame["duration"] = recordings.df["duration"].reindex(frame.index)
        frame["original_bandwidth"] = (
            recordings.df["sample_freq"].reindex(frame.index) / 2
        )
        segment_columns = [
            "id",
            "duration",
            "subset",
            "condition",
            "dataset",
            "corpusid",
            "source_utterance_id",
            "original_label",
            "original_spoof_det",
            "spoof_det",
            "neural_codec_resynth",
            "neural_codec_type",
            "original_bandwidth",
            "language",
            "speaker",
            "spoof_method",
            "spoof_access",
            "acoustic_system",
            "source_system_code",
            "spoof_system",
        ]
        segments = SegmentSet(frame[segment_columns].reset_index(drop=True))
        classes = {}
        for column in (
            "spoof_det",
            "neural_codec_resynth",
            "neural_codec_type",
            "language",
            "speaker",
            "spoof_method",
            "spoof_access",
            "acoustic_system",
            "original_label",
            "original_spoof_det",
            "spoof_system",
        ):
            class_info = self._class_info(frame, column)
            if class_info is not None:
                classes[column] = class_info
        classes.update(
            add_component_usage(
                segments,
                vocoder_default=segments["neural_codec_type"]
                .map(CODEC_VOCODER_USAGE)
                .where(segments["neural_codec_resynth"].eq("Y")),
                known_originals=segments["original_spoof_det"].eq("bonafide")
                & segments["neural_codec_resynth"].eq("N"),
            )
        )
        dataset = HyperDataset(
            segments=segments,
            recordings=recordings,
            classes=classes,
            trials=trials or None,
            sparse_trials=False,
        )
        dataset.save(self.output_dir)
        logging.info(
            "Prepared CodecFake Xie %s: %d recordings, %d trials",
            self.subset,
            len(segments),
            len(trials),
        )
