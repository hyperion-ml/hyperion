"""Prepare the extracted CodecFake+ corpus."""

import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from jsonargparse import ArgumentParser

from ..utils import ClassInfo, HyperDataset, RecordingSet, SegmentSet, TrialKey
from ..utils.misc import PathLike
from .data_prep import DataPrep
from .spoof_components import CODEC_VOCODER_USAGE, add_component_usage


class CodecFakePlusDataPrep(DataPrep):
    """Convert the CodecFake+ CoRS and CoSG release to Hyperion manifests.

    Codec-only reconstruction remains bona fide for spoof detection and is
    identified independently through ``neural_codec_resynth``.

    Attributes:
        corpus_dir: Extracted CodecFake+ root directory.
        output_dir: Destination HyperDataset directory.
        subset: Requested speaker split or ``all``.
        components: Selected release components.
        use_kaldi_ids: Whether to prefix IDs with normalized speaker IDs.
        target_sample_freq: Optional downstream sample frequency.
        num_threads: Workers used to inspect audio headers.
    """

    _SUBSETS = ("train", "dev", "eval", "all")
    _COMPONENTS = ("cors", "maskgct_vctk", "cosg")
    _DEV_SPEAKERS = {"p226", "p229"}
    _EVAL_SPEAKERS = {"p227", "p228"}
    _ALIASES = {
        "xcodec_hubert_libirispeech": "xcodec_hubert_librispeech",
        "xocdec_hubert_general_audio": "xcodec_hubert_general_audio",
    }
    _CONFIGS = {
        "SpeechTokenizer_hubert_avg": ("SpeechTokenizer", "Mvq", "Sem", "Time", None),
        "DAC24": ("DAC", "Mvq", "None", "Time", None),
        "HiFi_Codec_16k_320d_large_universal": (
            "HiFi-Codec",
            "Mvq",
            "None",
            "Time",
            None,
        ),
        "Encodec_6b24k": ("EnCodec", "Mvq", "None", "Time", None),
        "Encodec_24b24k": ("EnCodec", "Mvq", "None", "Time", None),
        "SemantiCodec_1.40kbps_16k": ("SemantiCodec", "Mvq", "Sem", "Freq", None),
        "SemantiCodec_0.70kbps_16k": ("SemantiCodec", "Mvq", "Sem", "Freq", None),
        "SemantiCodec_0.35kbps_16k": ("SemantiCodec", "Mvq", "Sem", "Freq", None),
        "FunCodec_en-libritts-16k-gr1nq32ds320": (
            "FunCodec",
            "Mvq",
            "None",
            "Freq",
            None,
        ),
        "FunCodec_zh_en-general-16k-nq32ds320": (
            "FunCodec",
            "Mvq",
            "None",
            "Time",
            None,
        ),
        "FACodec_encodec-decoder-v2_16k": ("FACodec", "Mvq", "Disent", "Time", None),
        "llm_codec": ("LLM-Codec", "Mvq", "Sem", "Time", None),
        "wavtokenizer_small_320_24k_4096": (
            "WavTokenizer",
            "Svq",
            "None",
            "Freq",
            None,
        ),
        "wavtokenizer_medium_320_24k_4096": (
            "WavTokenizer",
            "Svq",
            "None",
            "Freq",
            None,
        ),
        "languagecodec": ("Language-Codec", "Mvq", "None", "Freq", None),
        "hilcodec_speech": ("HILCodec", "Mvq", "None", "Time", None),
        "vocos_encodec_6": ("Vocos", "Mvq", "None", "Freq", "Vocos"),
        "vocos_encodec_12": ("Vocos", "Mvq", "None", "Freq", "Vocos"),
        "socodec_16384x4_120ms_16khz_chinese": (
            "SoCodec",
            "Mvq",
            "Disent",
            "Freq",
            None,
        ),
        "snac_24khz": ("SNAC", "Mvq", "None", "Time", None),
        "snac_44khz": ("SNAC", "Mvq", "None", "Time", None),
        "xcodec_hubert_librispeech": ("X-Codec", "Mvq", "Sem", "Time", None),
        "xcodec_hubert_general_audio": ("X-Codec", "Mvq", "Sem", "Time", None),
        "audiodec_24k_320d": ("AudioDec", "Mvq", "None", "Freq", None),
        "bigcodec": ("BigCodec", "Svq", "None", "Time", None),
        "ticodec_1g1r": ("TiCodec", "Svq", "Disent", "Time", None),
        "ticodec_1g2r": ("TiCodec", "Mvq", "Disent", "Time", None),
        "ticodec_1g4r": ("TiCodec", "Mvq", "Disent", "Time", None),
        "mini": ("Mimi", "Mvq", "Sem", "Time", None),
        "spectralcodecs": ("SpectralCodecs", "Scq", "None", "Freq", None),
        "sqcodec50dim9": ("SQ-Codec", "Scq", "None", "Time", None),
        "encodec_mel": ("EnCodec", None, None, None, None),
    }
    _COSG_MODELS = {
        "CLAMTTS": ("CLaM-TTS", "Mel-VAE", "Mvq", "None", "Freq", "TTS", "LA"),
        "ELLAV": ("ELLA-V", "EnCodec", "Mvq", "None", "Time", "unknown", None),
        "GPST": ("GPST", "EnCodec", "Mvq", "None", "Time", "unknown", None),
        "MASKGCT": ("MaskGCT", "DAC-Vocos", "Mvq", "None", "Freq", "TTS", "LA"),
        "NS2": (
            "NaturalSpeech2",
            "SoundStream",
            "Mvq",
            "None",
            "Time",
            "unknown",
            None,
        ),
        "NS3": ("NaturalSpeech3", "FACodec", "Mvq", "Disent", "Time", "unknown", None),
        "RALLE": ("RALL-E", "EnCodec", "Mvq", "None", "Time", "unknown", None),
        "SIMPLESPEECH1": (
            "SimpleSpeech1",
            "SQ-Codec",
            "Scq",
            "None",
            "Time",
            "unknown",
            None,
        ),
        "SIMPLESPEECH2": (
            "SimpleSpeech2",
            "SQ-Codec",
            "Scq",
            "None",
            "Time",
            "unknown",
            None,
        ),
        "SINGLECODEC": (
            "VALL-E-S",
            "Single-Codec",
            "Svq",
            "Disent",
            "Freq",
            "unknown",
            None,
        ),
        "SPEECHX": ("SpeechX", "EnCodec", "Mvq", "None", "Time", "unknown", None),
        "TACOLM": ("TacoLM", "EnCodec", "Mvq", "None", "Time", "unknown", None),
        "TI1G1R": ("VALL-E-T", "TiCodec", "Svq", "Disent", "Time", "unknown", None),
        "UNIAUDIO": ("UniAudio", "EnCodec", "Mvq", "None", "Time", "unknown", None),
        "USLM": ("USLM", "SpeechTokenizer", "Mvq", "Sem", "Time", "unknown", None),
        "VALLE": ("VALL-E", "EnCodec", "Mvq", "None", "Time", "unknown", None),
        "VIOLA": ("VioLA", "EnCodec", "Mvq", "None", "Time", "unknown", None),
    }
    _TAXONOMY = {
        "Mvq": "multi_codebook_vq",
        "Svq": "single_codebook_vq",
        "Scq": "scalar_quantization",
        "None": "none",
        "Sem": "semantic",
        "Disent": "disentanglement",
        "Time": "time",
        "Freq": "frequency",
    }

    def __init__(
        self,
        corpus_dir: PathLike,
        output_dir: PathLike,
        subset: str = "all",
        components: Optional[Sequence[str]] = None,
        use_kaldi_ids: bool = False,
        target_sample_freq: Optional[int] = None,
        num_threads: int = 10,
    ) -> None:
        if subset not in self._SUBSETS:
            raise ValueError(f"subset must be one of {self._SUBSETS}, got {subset!r}")
        selected = self._COMPONENTS if components is None else components
        unknown = sorted(set(selected) - set(self._COMPONENTS))
        if unknown or not selected:
            raise ValueError(
                f"components must contain one or more of {self._COMPONENTS}; unknown={unknown}"
            )
        if num_threads < 1:
            raise ValueError("num_threads must be at least 1")
        super().__init__(
            corpus_dir, output_dir, use_kaldi_ids, target_sample_freq, num_threads
        )
        self.subset = subset
        self.components = tuple(
            name for name in self._COMPONENTS if name in set(selected)
        )
        if self.components == ("cosg",) and subset in {"train", "dev"}:
            raise ValueError(
                "CoSG is evaluation-only and cannot be prepared for train/dev"
            )

    @staticmethod
    def dataset_name() -> str:
        """Return the CLI registration name."""
        return "codec_fake_plus"

    @staticmethod
    def add_class_args(parser: ArgumentParser) -> None:
        """Add common and CodecFake+ CLI arguments."""
        DataPrep.add_class_args(parser)
        parser.add_argument(
            "--subset", choices=CodecFakePlusDataPrep._SUBSETS, default="all"
        )
        parser.add_argument(
            "--components",
            nargs="+",
            choices=CodecFakePlusDataPrep._COMPONENTS,
            default=list(CodecFakePlusDataPrep._COMPONENTS),
        )

    def _split(self, speaker: str) -> str:
        if speaker in self._DEV_SPEAKERS:
            return "dev"
        if speaker in self._EVAL_SPEAKERS:
            return "eval"
        return "train"

    @staticmethod
    def _speaker_id(speaker: Optional[str]) -> Optional[str]:
        if speaker is None:
            return None
        if not re.fullmatch(r"[ps]\d+", speaker):
            raise ValueError(f"Invalid VCTK speaker identifier: {speaker!r}")
        return f"vctk-{speaker}"

    @classmethod
    def _read_cors(cls, path: Path) -> List[Dict[str, str]]:
        if not path.is_file():
            raise FileNotFoundError(f"Required CodecFake+ protocol is missing: {path}")
        rows: Dict[str, Dict[str, str]] = {}
        with path.open(encoding="utf-8-sig") as stream:
            for line_no, line in enumerate(stream, 1):
                fields = line.split()
                if not fields:
                    continue
                if len(fields) != 3:
                    raise ValueError(
                        f"{path}:{line_no}: expected 3 fields, got {len(fields)}"
                    )
                speaker, filename, label = fields
                if (
                    Path(filename).name != filename
                    or "/" in filename
                    or "\\" in filename
                    or Path(filename).suffix.lower() != ".wav"
                ):
                    raise ValueError(f"{path}:{line_no}: invalid basename {filename!r}")
                match = re.fullmatch(r"([ps]\d+_\d+)(?:_(.+))?\.wav", filename)
                if match is None or match.group(1).split("_")[0] != speaker:
                    raise ValueError(
                        f"{path}:{line_no}: filename/speaker mismatch: {speaker} {filename}"
                    )
                original_label = label
                label = label.lower()
                if label not in {"bonafide", "spoof"}:
                    raise ValueError(f"{path}:{line_no}: unsupported label {label!r}")
                prior = rows.get(filename)
                if prior is not None:
                    raise ValueError(
                        f"{path}:{line_no}: duplicate or conflicting entry for {filename!r}"
                    )
                suffix = match.group(2)
                if (suffix is None) != (label == "bonafide"):
                    raise ValueError(
                        f"{path}:{line_no}: label conflicts with filename suffix {suffix!r}"
                    )
                protocol_suffix = suffix or ""
                if suffix is not None and suffix not in cls._CONFIGS:
                    suffix = cls._ALIASES.get(suffix, suffix)
                    if suffix not in cls._CONFIGS:
                        raise ValueError(
                            f"{path}:{line_no}: unsupported codec suffix {match.group(2)!r}"
                        )
                rows[filename] = {
                    "speaker": speaker,
                    "filename": filename,
                    "suffix": suffix or "",
                    "protocol_suffix": protocol_suffix,
                    "label": label,
                    "original_label": original_label,
                }
        return list(rows.values())

    @classmethod
    def _read_cosg(cls, path: Path) -> List[Dict[str, str]]:
        if not path.is_file():
            raise FileNotFoundError(f"Required CodecFake+ protocol is missing: {path}")
        rows: Dict[str, Dict[str, str]] = {}
        with path.open(encoding="utf-8-sig") as stream:
            for line_no, line in enumerate(stream, 1):
                fields = line.split()
                if not fields:
                    continue
                if len(fields) != 6:
                    raise ValueError(
                        f"{path}:{line_no}: expected 6 fields, got {len(fields)}"
                    )
                model, clip_id, quantizer, auxiliary, domain, raw_label = fields
                if model not in cls._COSG_MODELS:
                    raise ValueError(
                        f"{path}:{line_no}: unsupported CoSG model {model!r}"
                    )
                if (
                    not re.fullmatch(r"[A-Za-z0-9_-]+", clip_id)
                    or "/" in clip_id
                    or "\\" in clip_id
                ):
                    raise ValueError(f"{path}:{line_no}: invalid clip ID {clip_id!r}")
                label = raw_label.lower()
                if label not in {"bonafide", "spoof"}:
                    raise ValueError(
                        f"{path}:{line_no}: unsupported label {raw_label!r}"
                    )
                values = (quantizer, auxiliary, domain)
                if label == "bonafide":
                    if values != ("Real", "Real", "Real"):
                        raise ValueError(
                            f"{path}:{line_no}: genuine CoSG row has non-Real taxonomy"
                        )
                elif (
                    quantizer not in {"Mvq", "Svq", "Scq"}
                    or auxiliary not in {"None", "Sem", "Disent"}
                    or domain not in {"Time", "Freq"}
                ):
                    raise ValueError(
                        f"{path}:{line_no}: invalid CoSG taxonomy {values!r}"
                    )
                if clip_id in rows:
                    raise ValueError(
                        f"{path}:{line_no}: duplicate CoSG clip ID {clip_id!r}"
                    )
                rows[clip_id] = {
                    "model": model,
                    "clip_id": clip_id,
                    "quantizer": quantizer,
                    "auxiliary": auxiliary,
                    "domain": domain,
                    "label": label,
                    "original_label": raw_label,
                }
        return list(rows.values())

    def _wanted_subset(self, split: str) -> bool:
        return self.subset == "all" or self.subset == split

    def _prepare(self) -> None:
        if not self.corpus_dir.is_dir():
            raise FileNotFoundError(
                f"CodecFake+ corpus directory not found: {self.corpus_dir}"
            )
        cors_dir, cosg_dir = self.corpus_dir / "CoRS", self.corpus_dir / "CoSG"
        cors_rows: List[Dict[str, object]] = []
        cosg_rows: List[Dict[str, object]] = []
        alias_count = 0
        missing: Dict[str, int] = {}
        # Read the protocol before scanning so a selected subset can be indexed once.
        cors_protocol = (
            self._read_cors(self.corpus_dir / "CoRS_labels.txt")
            if set(self.components) & {"cors", "maskgct_vctk"}
            else []
        )
        cosg_protocol = (
            self._read_cosg(self.corpus_dir / "CoSG_labels.txt")
            if "cosg" in self.components and self.subset in {"all", "eval"}
            else []
        )
        cors_names = (
            {entry.name for entry in cors_dir.iterdir() if entry.is_file()}
            if cors_protocol
            else set()
        )
        cosg_names = (
            {entry.name for entry in cosg_dir.iterdir() if entry.is_file()}
            if cosg_protocol
            else set()
        )
        protocol_by_name: Dict[str, Dict[str, str]] = {}
        for item in cors_protocol:
            actual = item["filename"]
            suffix = item["suffix"]
            protocol_suffix = item["protocol_suffix"]
            if protocol_suffix in self._ALIASES:
                actual = (
                    actual[: -(len(protocol_suffix) + 4)]
                    + self._ALIASES[protocol_suffix]
                    + ".wav"
                )
            if actual != item["filename"]:
                alias_count += 1
            if actual in protocol_by_name:
                raise ValueError(
                    "CoRS protocol filename aliases resolve to the same extracted "
                    f"filename {actual!r}"
                )
            protocol_by_name[actual] = item
        # Convert protocol rows to selected VCTK originals and the 31 released reconstructions.
        for actual, item in protocol_by_name.items():
            split = self._split(item["speaker"])
            suffix = item["suffix"]
            if not self._wanted_subset(split):
                continue
            if (suffix and "cors" not in self.components) or (
                not suffix and "cors" not in self.components
            ):
                continue
            if actual not in cors_names:
                missing_key = f"{split}/cors/{item['suffix'] or 'original'}"
                missing[missing_key] = missing.get(missing_key, 0) + 1
                continue
            suffix = item["suffix"]
            if suffix and suffix == "encodec_mel":
                continue
            path = cors_dir / actual
            base = re.match(r"([ps]\d+_\d+)", Path(actual).stem).group(1)
            if not suffix:
                segment_id = f"codec_fake_plus-vctk-{base}"
                metadata = self._base_metadata(
                    segment_id,
                    path,
                    split,
                    "vctk_original",
                    item["speaker"],
                    base,
                    "protocol",
                    "bonafide",
                    "N",
                    None,
                    None,
                )
                metadata["original_label"] = item["original_label"]
                cors_rows.append(metadata)
            else:
                family, q, aux, domain, vocoder = self._CONFIGS[suffix]
                segment_id = f"codec_fake_plus-cors-{Path(actual).stem}"
                metadata = self._base_metadata(
                    segment_id,
                    path,
                    split,
                    "cors",
                    item["speaker"],
                    base,
                    "protocol",
                    "bonafide",
                    "Y",
                    family,
                    suffix,
                )
                metadata["original_label"] = item["original_label"]
                metadata.update(self._taxonomy(q, aux, domain))
                metadata["vocoder"] = vocoder
                cors_rows.append(metadata)

        special_names = set()

        # Exact suffix groups omitted from the CoRS protocol.
        if cors_protocol and (
            "cors" in self.components or "maskgct_vctk" in self.components
        ):
            for filename in cors_names:
                if not (
                    filename.endswith("_encodec_mel.wav")
                    or filename.endswith("_maskgct.wav")
                ):
                    continue
                match = re.fullmatch(r"([ps]\d+_\d+)_([a-z0-9_]+)\.wav", filename)
                if match is None:
                    continue
                base, kind = match.group(1), match.group(2)
                special_names.add(filename)
                speaker = base.split("_")[0]
                split = self._split(speaker)
                if not self._wanted_subset(split):
                    continue
                if kind == "encodec_mel" and "cors" in self.components:
                    path = cors_dir / filename
                    segment_id = f"codec_fake_plus-cors-{Path(filename).stem}"
                    row = self._base_metadata(
                        segment_id,
                        path,
                        split,
                        "cors",
                        speaker,
                        base,
                        "filename_policy",
                        "bonafide",
                        "Y",
                        "EnCodec",
                        "encodec_mel",
                    )
                    row.update(self._taxonomy(None, None, None))
                    row.update(
                        {
                            "neural_codec_quantizer": "unknown",
                            "neural_codec_auxiliary_objective": "unknown",
                            "neural_codec_decoder_domain": "unknown",
                        }
                    )
                    cors_rows.append(row)
                elif kind == "maskgct" and "maskgct_vctk" in self.components:
                    path = cors_dir / filename
                    segment_id = f"codec_fake_plus-maskgct_vctk-{Path(filename).stem}"
                    row = self._base_metadata(
                        segment_id,
                        path,
                        split,
                        "maskgct_vctk",
                        speaker,
                        None,
                        "filename_policy",
                        "spoof",
                        "N",
                        "DAC-Vocos",
                        None,
                    )
                    row.update(
                        {
                            "spoof_method": "TTS",
                            "spoof_access": "LA",
                            "acoustic_system": "MaskGCT",
                            "spoof_system": "codec_fake_plus-MaskGCT",
                            "vocoder": "Vocos",
                            "corpusid": "vctk",
                        }
                    )
                    row.update(self._taxonomy("Mvq", "None", "Freq"))
                    cors_rows.append(row)

        extras = cors_names - protocol_by_name.keys() - special_names
        if extras:
            logging.warning(
                "Ignoring %d unrecognized CoRS files (first: %s)",
                len(extras),
                sorted(extras)[:5],
            )

        # MaskGCT comparison pool: include base bona-fide clips once, even when cors is omitted.
        if "maskgct_vctk" in self.components and cors_protocol:
            mask_bases = {
                Path(name).stem.removesuffix("_maskgct")
                for name in cors_names
                if name.endswith("_maskgct.wav")
            }
            present_ids = {str(row["id"]) for row in cors_rows}
            by_base = {
                re.match(r"([ps]\d+_\d+)", name).group(1): (name, item)
                for name, item in protocol_by_name.items()
                if not item["suffix"]
            }
            for base in sorted(mask_bases):
                if base not in by_base:
                    logging.warning(
                        "MaskGCT base has no bona-fide protocol row: %s", base
                    )
                    continue
                name, item = by_base[base]
                split = self._split(item["speaker"])
                if not self._wanted_subset(split) or name not in cors_names:
                    continue
                segment_id = f"codec_fake_plus-vctk-{base}"
                if segment_id not in present_ids:
                    cors_rows.append(
                        self._base_metadata(
                            segment_id,
                            cors_dir / name,
                            split,
                            "vctk_original",
                            item["speaker"],
                            base,
                            "protocol",
                            "bonafide",
                            "N",
                            None,
                            None,
                        )
                    )
                    cors_rows[-1]["original_label"] = item["original_label"]
                    present_ids.add(segment_id)

        for item in cosg_protocol:
            clip = item["clip_id"]
            filename = f"{clip}.wav"
            if filename not in cosg_names:
                missing_key = f"eval/cosg/{item['model']}"
                missing[missing_key] = missing.get(missing_key, 0) + 1
                continue
            model = item["model"]
            (
                system,
                codec_family,
                q_default,
                aux_default,
                domain_default,
                method,
                access,
            ) = self._COSG_MODELS[model]
            bona = item["label"] == "bonafide"
            speaker = None
            seg_id = f"codec_fake_plus-cosg-{clip}"
            row = self._base_metadata(
                seg_id,
                cosg_dir / filename,
                "eval",
                "cosg",
                speaker,
                None,
                "protocol",
                "bonafide" if bona else "spoof",
                "N",
                None if bona else codec_family,
                None if bona else model,
            )
            row.update(
                {
                    "condition": model,
                    "language": "eng",
                    "original_label": item["original_label"],
                    "label_source": "protocol",
                    "acoustic_system": None if bona else system,
                    "spoof_system": None if bona else f"codec_fake_plus-{system}",
                    "spoof_method": None if bona or method == "unknown" else method,
                    "spoof_access": None if bona else access,
                    "corpusid": "E2TTS" if model == "MASKGCT" else None,
                }
            )
            if bona:
                row.update(self._taxonomy(None, None, None))
            else:
                q, aux, domain = item["quantizer"], item["auxiliary"], item["domain"]
                row.update(
                    self._taxonomy(
                        q or q_default, aux or aux_default, domain or domain_default
                    )
                )
            if model == "MASKGCT" and not bona:
                row["vocoder"] = "Vocos"
            if model == "CLAMTTS" and not bona:
                row["vocoder"] = "BigVGAN"
                row["vocoder_resynth"] = "N"
            cosg_rows.append(row)

        rows = cors_rows + cosg_rows
        if not rows:
            raise ValueError("CodecFake+ selection contains no available audio")
        ids = [row["id"] for row in rows]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate CodecFake+ segment IDs were generated")
        if self.use_kaldi_ids:
            unknown_speakers = [row["id"] for row in rows if row["speaker"] is None]
            if unknown_speakers:
                raise ValueError(
                    "--use-kaldi-ids requires known speakers; CoSG contains unknown speakers"
                )
            for row in rows:
                row["id"] = f"{row['speaker']}-{row['id']}"

        frame = pd.DataFrame(rows)
        frame = frame.sort_values("id", kind="stable").reset_index(drop=True)
        recordings = RecordingSet(frame[["id", "storage_path"]].copy())
        num_workers = min(self.num_threads, len(recordings))
        chunks = np.array_split(recordings.index.to_numpy(), num_workers)
        futures = []
        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            for chunk_ids in chunks:
                part = RecordingSet(recordings.df.loc[chunk_ids].reset_index(drop=True))
                futures.append(pool.submit(RecordingSet._get_durations, part, 1, 1))
            results = [future.result() for future in as_completed(futures)]
        inspected = {
            recording_id: (sample_freq, duration)
            for ids_part, sample_freqs, durations in results
            for recording_id, sample_freq, duration in zip(
                ids_part, sample_freqs, durations
            )
        }
        frame["sample_freq"] = [inspected[key][0] for key in frame.id]
        frame["duration"] = [inspected[key][1] for key in frame.id]
        frame["original_bandwidth"] = frame.sample_freq / 2
        frame["original_spoof_det"] = (
            frame["original_label"].astype("string").str.strip().str.lower()
        )
        tts = frame["spoof_method"].eq("TTS")
        frame["tts_vc_target_speaker"] = frame["speaker"].where(tts)
        frame.loc[tts, "speaker"] = pd.NA
        if self.target_sample_freq is not None:
            frame["target_sample_freq"] = self.target_sample_freq
        seg_columns = [
            "id",
            "duration",
            "subset",
            "component",
            "condition",
            "dataset",
            "corpusid",
            "language",
            "speaker",
            "tts_vc_target_speaker",
            "original_segment",
            "source_utterance_id",
            "original_label",
            "original_spoof_det",
            "label_source",
            "spoof_det",
            "spoof_system",
            "spoof_method",
            "spoof_access",
            "acoustic_system",
            "vocoder",
            "vocoder_resynth",
            "original_bandwidth",
            "neural_codec_resynth",
            "neural_codec_type",
            "codec",
            "neural_codec_quantizer",
            "neural_codec_auxiliary_objective",
            "neural_codec_decoder_domain",
        ]
        segments = SegmentSet(
            frame[[column for column in seg_columns if column in frame]].copy()
        )
        rec_columns = ["id", "storage_path", "duration", "sample_freq"] + (
            ["target_sample_freq"] if self.target_sample_freq is not None else []
        )
        recordings = RecordingSet(frame[rec_columns].copy())
        classes = self._make_classes(frame)
        trials = self._make_trials(frame)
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
        HyperDataset(
            segments=segments,
            recordings=recordings,
            classes=classes,
            trials=trials,
            sparse_trials=False,
        ).save(self.output_dir)
        logging.info(
            "Prepared CodecFake+ %s (%s): %d segments; aliases=%d missing=%s",
            self.subset,
            self.components,
            len(frame),
            alias_count,
            missing,
        )

    def _base_metadata(
        self,
        segment_id: str,
        path: Path,
        split: str,
        component: str,
        source_speaker: Optional[str],
        source_utt: Optional[str],
        label_source: str,
        spoof_det: str,
        resynth: str,
        codec_type: Optional[str],
        codec: Optional[str],
    ) -> Dict[str, object]:
        speaker = (
            self._speaker_id(source_speaker) if source_speaker is not None else None
        )
        is_tts = spoof_det == "spoof"
        return {
            "id": segment_id,
            "storage_path": str(path.absolute()),
            "duration": None,
            "sample_freq": None,
            "subset": split,
            "component": component,
            "condition": codec or component,
            "dataset": CodecFakePlusDataPrep.dataset_name(),
            "corpusid": "vctk" if source_speaker else None,
            "language": "eng" if source_speaker else None,
            "speaker": speaker,
            "original_segment": path.stem,
            "source_utterance_id": source_utt,
            "original_label": None,
            "label_source": label_source,
            "spoof_det": spoof_det,
            "spoof_system": "codec_fake_plus-TTS" if is_tts else None,
            "spoof_method": None,
            "spoof_access": None,
            "acoustic_system": None,
            "vocoder": None,
            "vocoder_resynth": None,
            "original_bandwidth": None,
            "neural_codec_resynth": resynth,
            "neural_codec_type": codec_type,
            "codec": codec,
            "neural_codec_quantizer": None,
            "neural_codec_auxiliary_objective": None,
            "neural_codec_decoder_domain": None,
        }

    @staticmethod
    def _taxonomy(
        quantizer: Optional[str], auxiliary: Optional[str], domain: Optional[str]
    ) -> Dict[str, Optional[str]]:
        normalize = CodecFakePlusDataPrep._TAXONOMY
        return {
            "neural_codec_quantizer": normalize.get(quantizer) if quantizer else None,
            "neural_codec_auxiliary_objective": (
                normalize.get(auxiliary) if auxiliary else None
            ),
            "neural_codec_decoder_domain": normalize.get(domain) if domain else None,
        }

    @staticmethod
    def _make_classes(frame: pd.DataFrame) -> Dict[str, ClassInfo]:
        columns = (
            "spoof_det",
            "original_spoof_det",
            "neural_codec_resynth",
            "neural_codec_type",
            "speaker",
            "language",
            "spoof_system",
            "spoof_method",
            "spoof_access",
            "acoustic_system",
            "vocoder",
            "vocoder_resynth",
            "neural_codec_quantizer",
            "neural_codec_auxiliary_objective",
            "neural_codec_decoder_domain",
        )
        result: Dict[str, ClassInfo] = {}
        for column in columns:
            values = sorted(frame[column].dropna().astype(str).unique())
            if not values:
                continue
            if column == "spoof_det":
                values = [value for value in ("bonafide", "spoof") if value in values]
            elif column == "neural_codec_resynth":
                values = [value for value in ("N", "Y") if value in values]
            result[column] = ClassInfo(
                pd.DataFrame({"id": values, "class_idx": range(len(values))})
            )
        return result

    @staticmethod
    def _key(frame: pd.DataFrame, mode: str) -> TrialKey:
        frame = frame.sort_values("id", kind="stable")
        target = (
            frame["spoof_det"].eq("bonafide").to_numpy()
            if mode == "spoof_det"
            else frame["neural_codec_resynth"].eq("N").to_numpy()
        )
        return TrialKey(
            model_set=["bonafide" if mode == "spoof_det" else "non_resynth"],
            seg_set=frame["id"].to_numpy(),
            tar=target[np.newaxis, :],
            non=(~target)[np.newaxis, :],
        )

    @classmethod
    def _make_trials(cls, frame: pd.DataFrame) -> Dict[str, TrialKey]:
        trials: Dict[str, TrialKey] = {}
        for split in ("dev", "eval"):
            selected = frame.loc[frame.subset == split]
            if selected.empty:
                continue
            spoof = selected.loc[selected.spoof_det.isin(("bonafide", "spoof"))]
            if set(spoof.spoof_det) == {"bonafide", "spoof"}:
                trials[f"trials_spoof_det_{split}"] = cls._key(spoof, "spoof_det")
            elif not spoof.empty:
                logging.info(
                    "Omitting one-class spoof-detection key for CodecFake+ %s (%s)",
                    split,
                    sorted(spoof.spoof_det.unique()),
                )
            mask_attack = spoof.loc[spoof.component == "maskgct_vctk"]
            mask_bases = set(
                mask_attack.original_segment.astype(str).str.removesuffix("_maskgct")
            )
            mask = pd.concat(
                [
                    mask_attack,
                    spoof.loc[
                        (spoof.component == "vctk_original")
                        & spoof.source_utterance_id.isin(mask_bases)
                    ],
                ],
                ignore_index=True,
            )
            if not mask.empty and set(mask.spoof_det) == {"bonafide", "spoof"}:
                trials[f"trials_spoof_det_maskgct_vctk_{split}"] = cls._key(
                    mask, "spoof_det"
                )
            cosg = selected.loc[selected.component == "cosg"]
            if set(cosg.spoof_det) == {"bonafide", "spoof"}:
                trials[f"trials_spoof_det_cosg_{split}"] = cls._key(cosg, "spoof_det")
                for model in sorted(cosg.condition.unique()):
                    model_rows = cosg.loc[cosg.condition == model]
                    if set(model_rows.spoof_det) == {"bonafide", "spoof"}:
                        trials[f"trials_spoof_det_cosg_{split}_{model}"] = cls._key(
                            model_rows, "spoof_det"
                        )
            resynth = selected.loc[
                selected.component.isin(("cors", "vctk_original"))
                & selected.neural_codec_resynth.isin(("N", "Y"))
            ]
            if resynth.neural_codec_resynth.nunique() == 2:
                trials[f"trials_neural_codec_resynth_{split}"] = cls._key(
                    resynth, "neural_codec_resynth"
                )
            for codec in sorted(
                resynth.loc[resynth.neural_codec_resynth == "Y", "codec"]
                .dropna()
                .unique()
            ):
                codec_rows = resynth.loc[
                    (resynth.neural_codec_resynth == "Y") & resynth.codec.eq(codec)
                ]
                source = resynth.loc[resynth.component == "vctk_original"]
                subset_rows = pd.concat(
                    [source, codec_rows], ignore_index=True
                ).drop_duplicates("id")
                if subset_rows.neural_codec_resynth.nunique() == 2:
                    trials[f"trials_neural_codec_resynth_{split}_{codec}"] = cls._key(
                        subset_rows, "neural_codec_resynth"
                    )
        return trials
