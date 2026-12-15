"""
Copyright 2024 Johns Hopkins University  (Author: Jesus Villalba)
Apache 2.0  (http://www.apache.org/licenses/LICENSE-2.0)
"""

import glob
import logging
import re
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
from jsonargparse import ActionYesNo, ArgumentParser

from ..utils import ClassInfo, HyperDataset, RecordingSet, SegmentSet
from ..utils.misc import PathLike, urlretrieve_progress
from .asvspoof_acoustic import ACOUSTIC_SYSTEMS
from .asvspoof_vocoder import ASVSPOOF2019_VOCODERS, VCC2018_VOCODERS, VCC2020_VOCODERS
from .data_prep import DataPrep
from .spoof_components import add_component_usage

spoof_system_dict = {
    "A01": ["TTS", "neural-waveform"],
    "A02": ["TTS", "vocoder"],
    "A03": ["TTS", "vocoder"],
    "A04": ["TTS", "waveform-concatenation"],
    "A05": ["VC", "vocoder"],
    "A06": ["VC", "spectral-filtering"],
    "A07": ["TTS", "vocoder+GAN"],
    "A08": ["TTS", "neural-waveform"],
    "A09": ["TTS", "vocoder"],
    "A10": ["TTS", "neural-waveform"],
    "A11": ["TTS", "griffin-lim"],
    "A12": ["TTS", "neural-waveform"],
    "A13": ["TTS_VC", "waveform-concatenation+waveform-filtering"],
    "A14": ["TTS_VC", "vocoder"],
    "A15": ["TTS_VC", "neural-waveform"],
    "A16": ["TTS", "waveform-concatenation"],
    "A17": ["VC", "waveform-filtering"],
    "A18": ["VC", "vocoder"],
    "A19": ["VC", "spectral-filtering"],
}

# Challenge paper, Tables II and IV; bitrate ranges are nominal (kbps).
# The compound conditions have two separate bitrates, kept in their description.
_CODEC_CONDITIONS = {
    "LA": {
        "none": (None, None, None, None, None, 8000),
        "alaw": ("C02", "alaw", 64, 64, "64 kbps", 4000),
        "pstn": ("C03", "ulaw", None, None, "PSTN: unknown; u-law: 64 kbps", 4000),
        "g722": ("C04", "g722", 64, 64, "64 kbps", 8000),
        "ulaw": ("C05", "ulaw", 64, 64, "64 kbps", 4000),
        "gsm": ("C06", "gsm", 13, 13, "13 kbps", 4000),
        "opus": ("C07", "opus", None, None, "variable bitrate, nominal 16 kbps", 8000),
    },
    "DF": {
        "nocodec": (None, None, None, None, None, 8000),
        "low_mp3": ("C02", "mp3", 80, 120, "approximately 80-120 kbps", 8000),
        "high_mp3": ("C03", "mp3", 220, 260, "approximately 220-260 kbps", 8000),
        "low_m4a": ("C04", "aac", 20, 32, "approximately 20-32 kbps", 8000),
        "high_m4a": ("C05", "aac", 96, 112, "approximately 96-112 kbps", 8000),
        "low_ogg": ("C06", "ogg", 80, 96, "approximately 80-96 kbps", 8000),
        "high_ogg": ("C07", "ogg", 256, 320, "approximately 256-320 kbps", 8000),
        "mp3m4a": ("C08", "mp3+aac", None, None, "mp3 80-120; aac 96-112 kbps", 8000),
        "oggm4a": ("C09", "ogg+aac", None, None, "ogg 80-96; aac 96-112 kbps", 8000),
    },
}


def _get_vocoder(spoof_system):
    """Map ASVspoof 2021 LA systems to vocoder labels."""
    if pd.isna(spoof_system):
        return None
    return ASVSPOOF2019_VOCODERS.get(spoof_system)


class ASVSpoof2021DataPrep(DataPrep):
    """
    Prepares the ASVSpoof2021 dataset into structured tables for evaluation.

    Attributes:
        corpus_dir (PathLike): Root directory of the corpus.
        subset (str): One of ['la_eval', 'pa_eval', 'df_eval'].
        output_dir (PathLike): Output directory.
        spoof_access (str): Access type derived from subset ('LA', 'PA', or 'DF').
        subsubset (str): Cleaned sub-part of the subset string.
    """

    def __init__(
        self,
        corpus_dir: PathLike,
        subset: str,
        output_dir: PathLike,
        use_kaldi_ids: bool = False,
        target_sample_freq: Optional[int] = None,
        num_threads: int = 10,
    ):
        """Initializes ASVSpoof2021 data preparation parameters."""
        super().__init__(corpus_dir, output_dir, False, target_sample_freq, num_threads)

        self.subset = subset
        if "la" in self.subset:
            self.spoof_access = "LA"
        elif "pa" in self.subset:
            self.spoof_access = "PA"
        else:
            self.spoof_access = "DF"

        self.subsubset = self.subset[3:]

    @staticmethod
    def dataset_name():
        """Returns the dataset identifier name."""
        return "asvspoof2021"

    @staticmethod
    def add_class_args(parser: ArgumentParser) -> None:
        """
        Adds command-line arguments for ASVSpoof2021 preparation.

        Args:
            parser (ArgumentParser): Argument parser to which the options will be added.
        """
        DataPrep.add_class_args(parser)
        parser.add_argument(
            "--subset",
            choices=["la_eval", "pa_eval", "df_eval"],
            help="""if we prepare the data for ["la_eval", "pa_eval", "df_eval"]""",
            required=True,
        )

    def _get_vctk_vcc_metadata(self, df_meta: pd.DataFrame) -> pd.DataFrame:
        """
        Appends VCTK and optionally VCC metadata to existing metadata.

        Args:
            df_meta (pd.DataFrame): Main metadata.

        Returns:
            pd.DataFrame: Merged metadata.
        """
        file_path = (
            self.corpus_dir / f"ASVspoof2021_{self.spoof_access}_VCTK_MetaInfo.tsv"
        )
        df_meta2 = pd.read_csv(file_path, sep="\t", na_values="-")
        if self.spoof_access == "DF":
            file_path = (
                self.corpus_dir / f"ASVspoof2021_{self.spoof_access}_VCC_MetaInfo.tsv"
            )
            df_meta3 = pd.read_csv(file_path, sep="\t", na_values="-")
            df_meta2 = pd.concat((df_meta2, df_meta3), ignore_index=True)

        df_meta = pd.merge(
            df_meta, df_meta2, how="left", left_index=True, right_on="ASVspoof_ID"
        )
        df_meta.set_index(df_meta.file, inplace=True)
        rename_cols = {c: c.lower() for c in df_meta2.columns}
        df_meta.rename(columns=rename_cols, inplace=True)

        def vctk_speaker(value):
            if not isinstance(value, str):
                return None
            match = re.match(r"^(p\d+)(?:_|$)", value)
            return f"vctk-{match.group(1)}" if match else None

        df_meta["speaker"] = None
        if self.spoof_access in ["LA", "DF"]:
            df_meta["original_tts_vc_target_speaker"] = df_meta["tts_vc_target_speaker"]
            normalized_target = df_meta["tts_vc_target_speaker"].map(vctk_speaker)
            df_meta["tts_vc_target_speaker"] = normalized_target.combine_first(
                df_meta["tts_vc_target_speaker"]
            )
            df_meta.rename(columns={"tts_text": "text"}, inplace=True)
            bona = df_meta["spoof_det"] == "bonafide"
            vc = (df_meta["spoof_det"] == "spoof") & (df_meta["spoof_method"] == "VC")
            df_meta.loc[bona, "speaker"] = df_meta.loc[bona, "vctk_id"].map(
                vctk_speaker
            )
            df_meta.loc[vc, "speaker"] = df_meta.loc[vc, "vc_source_vctk_id"].map(
                vctk_speaker
            )
        else:
            df_meta["speaker"] = df_meta["vctk_id"].map(vctk_speaker)

        return df_meta

    def _add_codec_metadata(self, metadata: pd.DataFrame) -> None:
        """Expand released codec conditions into names, bitrate and bandwidth.

        Args:
            metadata: Trial metadata to update in place.
        """
        conditions = _CODEC_CONDITIONS[self.spoof_access]
        raw = metadata["codec"]
        invalid = raw.isna() | ~raw.isin(conditions)
        if invalid.any():
            raise ValueError(
                f"Unknown ASVspoof2021 {self.spoof_access} codec conditions: "
                f"{raw[invalid].unique().tolist()}"
            )
        metadata["codec_raw"] = raw
        prefix = f"asvspoof2021-{self.spoof_access.lower()}-"
        columns = (
            "codec",
            "codec_name",
            "codec_bitrate_min_kbps",
            "codec_bitrate_max_kbps",
            "codec_bitrate_description",
            "original_bandwidth",
        )
        for index, column in enumerate(columns):
            metadata[column] = raw.map(
                {key: value[index] for key, value in conditions.items()}
            )
        metadata["codec_name_raw"] = raw.where(metadata["codec"].notna())
        metadata["codec"] = metadata["codec"].map(
            lambda value: prefix + value if pd.notna(value) else None
        )

    def _get_metadata(self) -> pd.DataFrame:
        """
        Loads the trial metadata and augments with spoofing info and speaker IDs.

        Returns:
            pd.DataFrame: Full metadata for the current subset.
        """
        file_path = (
            self.corpus_dir / "keys" / self.spoof_access / "CM" / f"trial_metadata.txt"
        )
        if self.spoof_access == "LA":
            df_meta = pd.read_csv(
                file_path,
                sep=" ",
                header=None,
                names=[
                    "asvspoof_speaker",
                    "file",
                    "codec",
                    "tx_location",
                    "spoof_system",
                    "spoof_det",
                    "trim",
                    "subset",
                ],
                na_values="-",
            )
            df_meta.loc[df_meta["spoof_det"] == "bonafide", "spoof_system"] = pd.NA
        elif self.spoof_access == "PA":
            df_meta = pd.read_csv(
                file_path,
                sep=" ",
                header=None,
                names=[
                    "asvspoof_speaker",
                    "file",
                    "asv_room",
                    "asv_mic",
                    "asv_distance",
                    "adq_room",
                    "adq_mic",
                    "replay_device",
                    "adq_distance",
                    "spoof_det",
                    "trim",
                    "subset",
                ],
                na_values="-",
            )
        elif self.spoof_access == "DF":
            df_meta = pd.read_csv(
                file_path,
                sep=" ",
                header=None,
                names=[
                    "asvspoof_speaker",
                    "file",
                    "codec",
                    "source_dataset",
                    "spoof_system",
                    "spoof_det",
                    "trim",
                    "subset",
                    "original_vocoder_type",
                    "u1",
                    "u2",
                    "u3",
                    "u4",
                ],
                na_values="-",
            )
            df_meta.drop(columns=["u1", "u2", "u3", "u4"], inplace=True)

        if self.spoof_access in ("LA", "DF"):
            self._add_codec_metadata(df_meta)

        df_meta.loc[:, "asvspoof_speaker"] = df_meta["asvspoof_speaker"].apply(
            lambda x: f"ASVSpoof2021-{x}"
        )
        df_meta.loc[:, "spoof_access"] = df_meta["spoof_det"].apply(
            lambda x: None if x == "bonafide" else self.spoof_access
        )
        df_meta["language"] = "eng"
        if self.spoof_access == "LA":
            df_meta["vocoder"] = df_meta["spoof_system"].map(ASVSPOOF2019_VOCODERS)
            df_meta["waveform_generator_type"] = df_meta["spoof_system"].map(
                lambda x: spoof_system_dict[x][1] if x in spoof_system_dict else None
            )
        elif self.spoof_access == "DF":
            df_meta["vocoder"] = None
            for source, mapping in (
                ("asvspoof", ASVSPOOF2019_VOCODERS),
                ("vcc2018", VCC2018_VOCODERS),
                ("vcc2020", VCC2020_VOCODERS),
            ):
                mask = df_meta.source_dataset.eq(source) & df_meta.spoof_det.eq("spoof")
                df_meta.loc[mask, "vocoder"] = df_meta.loc[mask, "spoof_system"].map(
                    mapping
                )

        def get_ttsvc(x):
            if x in spoof_system_dict:
                return spoof_system_dict[x][0]
            else:
                return None

        if self.spoof_access in ["LA", "DF"]:
            df_meta.loc[:, "spoof_method"] = df_meta["spoof_system"].apply(get_ttsvc)
            if self.spoof_access == "DF":
                vcc_spoof = df_meta["spoof_det"].eq("spoof") & df_meta[
                    "source_dataset"
                ].isin(["vcc2018", "vcc2020"])
                df_meta.loc[vcc_spoof, "spoof_method"] = "VC"
            df_meta.loc[df_meta["spoof_det"] == "bonafide", "spoof_method"] = None
        else:
            df_meta.loc[:, "spoof_method"] = df_meta["spoof_det"].apply(
                lambda x: "replay" if x != "bonafide" else None
            )
        if self.spoof_access in ["LA", "DF"]:
            known_attack = (df_meta["spoof_det"] == "spoof") & df_meta[
                "spoof_system"
            ].notna()
            if self.spoof_access == "LA":
                df_meta.loc[known_attack, "spoof_system"] = (
                    "asvspoof2019-" + df_meta.loc[known_attack, "spoof_system"]
                )
            else:
                origins = {
                    "asvspoof": "asvspoof2019",
                    "vcc2018": "vcc2018",
                    "vcc2020": "vcc2020",
                }
                prefixes = df_meta.loc[known_attack, "source_dataset"].map(origins)
                if prefixes.isna().any():
                    unknown = df_meta.loc[known_attack, "source_dataset"][
                        prefixes.isna()
                    ].unique()
                    raise ValueError(
                        f"Unknown ASVspoof2021 DF attack sources: {unknown}"
                    )
                df_meta.loc[known_attack, "spoof_system"] = (
                    prefixes + "-" + df_meta.loc[known_attack, "spoof_system"]
                )
            df_meta["acoustic_system"] = df_meta["spoof_system"].map(ACOUSTIC_SYSTEMS)
        df_meta.set_index(df_meta.file, drop=False, inplace=True)
        df_meta = self._get_vctk_vcc_metadata(df_meta)
        return df_meta

    def make_trials(self) -> Dict[str, Path]:
        """
        Generates and saves trial protocol CSV.

        Returns:
            Dict[str, Path]: Dictionary with a path to the trials file.
        """
        trials = {}
        dfs = []
        logging.info("making trials")
        file_path = (
            self.corpus_dir / "keys" / self.spoof_access / "ASV" / "trial_metadata.txt"
        )
        if self.spoof_access == "LA":
            columns = [
                "modelid",
                "segmentid",
                "codec",
                "tx_location",
                "spoof_system",
                "targettype",
                "trim",
                "subset",
            ]
        else:
            columns = [
                "modelid",
                "segmentid",
                "asv_room",
                "asv_mic",
                "asv_distance",
                "adq_room",
                "adq_mic",
                "replay_device",
                "adq_distance",
                "targettype",
                "trim",
                "subset",
            ]

        df = pd.read_csv(
            file_path,
            header=None,
            sep=" ",
            names=columns,
        )
        spoof_idx = df["targettype"] == "spoof"
        df.loc[spoof_idx, "spoof_det"] = "spoof"
        df.loc[spoof_idx, "targettype"] = "nontarget"

        df.sort_values(by=["modelid", "segmentid"], inplace=True)
        file_path = self.output_dir / f"trials.csv"
        df.to_csv(file_path, index=False)
        dfs.append(df)
        trials["trials"] = file_path
        return trials

    def _prepare(self):
        """
        Executes the data preparation workflow for ASVSpoof2021.
        """
        logging.info(
            "Peparing ASVSpoof 2021 %s corpus_dir:%s -> data_dir:%s",
            self.subset,
            self.corpus_dir,
            self.output_dir,
        )
        logging.info("getting audio meta-data")
        df_meta = self._get_metadata()

        rec_dir = self.corpus_dir / f"ASVspoof2021_{self.spoof_access}_{self.subsubset}"
        logging.info("searching audio files in %s", str(rec_dir))
        rec_files = list(rec_dir.glob("**/*.flac"))
        if not rec_files:
            # symlinks? try glob
            rec_files = [
                Path(f) for f in glob.iglob(f"{rec_dir}/**/*.flac", recursive=True)
            ]

        assert len(rec_files) > 0, "recording files not found"
        rec_files = [f for f in rec_files if f.with_suffix("").name in df_meta.index]
        assert len(rec_files) > 0, "recording files don't match metadata file"
        file_names = [f.with_suffix("").name for f in rec_files]

        if self.use_kaldi_ids:
            rec_ids = [f'{df_meta.loc[f,"asvspoof_speaker"]}-{f}' for f in file_names]
        else:
            rec_ids = file_names

        for id, file in zip(rec_ids, file_names):
            df_meta.loc[file, "id"] = id

        spk_map = df_meta[["file", "asvspoof_speaker"]]
        spk_map.set_index(spk_map.file, inplace=True)
        print(df_meta, spk_map)

        # put id column first and remove file column
        cols = ["id"] + [c for c in df_meta.columns if c not in ["id", "file"]]
        df_meta = df_meta[cols]
        # df_meta.drop(columns=["file"], inplace=True)

        file_paths = [str(r) for r in rec_files]
        logging.info("making RecordingSet")
        recs = pd.DataFrame({"id": rec_ids, "storage_path": file_paths})
        recs = RecordingSet(recs)
        recs.sort()

        logging.info("getting recording durations")
        recs.get_durations(self.num_threads)

        # self.get_recording_duration(recs)
        if self.target_sample_freq:
            recs["target_sample_freq"] = self.target_sample_freq

        df_meta["duration"] = recs.loc[df_meta["id"], "duration"].values
        logging.info("making SegmentsSet")
        segments = df_meta.replace("-", pd.NA)
        segments["language"] = "eng"
        if self.spoof_access == "PA":
            segments["original_bandwidth"] = 8000
        segments["dataset"] = self.dataset_name()
        segments["corpusid"] = self.dataset_name()
        segments = SegmentSet(segments)
        segments.sort()

        print(segments)

        logging.info("making speaker info file")
        uniq_speakers = np.unique(segments["speaker"].dropna())
        speakers = pd.DataFrame(
            {
                "id": uniq_speakers,
            }
        )
        speakers = ClassInfo(speakers)

        uniq_speakers = np.unique(segments["asvspoof_speaker"])
        asvspoof_speakers = pd.DataFrame(
            {
                "id": uniq_speakers,
            }
        )
        asvspoof_speakers = ClassInfo(asvspoof_speakers)

        logging.info("making spoofing/bonafide info file")
        spoof_det = ClassInfo(pd.DataFrame({"id": ["bonafide", "spoof"]}))

        logging.info("making spoof_method info file")
        spoof_method = ClassInfo(
            pd.DataFrame({"id": segments["spoof_method"].unique()}).dropna()
        )

        logging.info("making spoof access info file")
        spoof_access = ClassInfo(pd.DataFrame({"id": ["LA", "PA"]}))

        classes = {
            "speaker": speakers,
            "asvspoof_speaker": asvspoof_speakers,
            "spoof_det": spoof_det,
            "spoof_access": spoof_access,
            "spoof_method": spoof_method,
        }
        if "codec" in segments and segments["codec"].notna().any():
            codec_columns = [
                "codec",
                "codec_name",
                "codec_name_raw",
                "codec_bitrate_min_kbps",
                "codec_bitrate_max_kbps",
                "codec_bitrate_description",
                "original_bandwidth",
            ]
            codec_table = segments.df.loc[
                segments["codec"].notna(), codec_columns
            ].drop_duplicates("codec")
            codec_table = codec_table.sort_values("codec").rename(
                columns={"codec": "id"}
            )
            classes["codec"] = ClassInfo(codec_table.reset_index(drop=True))
        if "vocoder" in segments and segments["vocoder"].notna().any():
            logging.info("making vocoder info file")
            vocoder = ClassInfo(
                pd.DataFrame({"id": segments["vocoder"].unique()}).dropna()
            )
            classes["vocoder"] = vocoder

        if "spoof_system" in segments:
            logging.info("making spoof_system info file")
            spoof_system = ClassInfo(
                pd.DataFrame({"id": segments["spoof_system"].unique()}).dropna()
            )
            classes["spoof_system"] = spoof_system

        if "acoustic_system" in segments:
            classes["acoustic_system"] = ClassInfo(
                pd.DataFrame({"id": segments["acoustic_system"].dropna().unique()})
            )

        # if self.spoof_access == "PA":
        #     logging.info("making environment info file")
        #     environment = np.unique(segments["environment"].dropna())
        #     environment = ClassInfo(pd.DataFrame({"id": environment}))
        #     classes["environment"] = environment

        if self.subset in ["la_eval", "pa_eval"]:
            trials = self.make_trials()
        else:
            trials = None

        logging.info("making dataset")
        classes.update(
            add_component_usage(
                segments,
                vocoder_default=(
                    pd.Series("N", index=segments.index)
                    if self.spoof_access == "PA"
                    else segments["spoof_system"]
                    .map(
                        {
                            **{
                                f"asvspoof2019-A{i:02}": "N"
                                for i in (4, 6, 13, 16, 17, 19)
                            },
                            # Sprocket performs vocoder-free waveform filtering,
                            # despite the DF protocol's broad traditional category.
                            "vcc2018-HUB-B01": "N",
                            "vcc2018-SPO-B01": "N",
                            "vcc2018-HUB-N08": "N",
                        }
                    )
                    .combine_first(
                        segments.df.get(
                            "original_vocoder_type",
                            pd.Series(pd.NA, index=segments.index),
                        ).map(
                            {
                                "traditional_vocoder": "Y",
                                "neural_vocoder_nonautoregressive": "Y",
                                "neural_vocoder_autoregressive": "Y",
                            }
                        )
                    )
                ),
                neural_codec_default="N",
                known_originals=segments["spoof_det"].eq("bonafide"),
            )
        )
        dataset = HyperDataset(
            segments,
            classes=classes,
            recordings=recs,
            enrollments=None,
            trials=trials,
            sparse_trials=False,
        )
        logging.info("saving dataset at %s", self.output_dir)
        dataset.save(self.output_dir)
        logging.info(
            "datasets containts %d segments, %d speakers", len(segments), len(speakers)
        )
