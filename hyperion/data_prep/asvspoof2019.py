"""
Copyright 2024 Johns Hopkins University  (Author: Jesus Villalba)
Apache 2.0  (http://www.apache.org/licenses/LICENSE-2.0)
"""

import glob
import logging
import re
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from jsonargparse import ActionYesNo, ArgumentParser

from ..utils import ClassInfo, HyperDataset, RecordingSet, SegmentSet
from ..utils.misc import PathLike, urlretrieve_progress
from .asvspoof_acoustic import ACOUSTIC_SYSTEMS
from .asvspoof_vocoder import ASVSPOOF2019_VOCODERS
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


class ASVSpoof2019DataPrep(DataPrep):
    """
    Prepares the ASVSpoof2019 dataset into structured tables for evaluation and enrollment.

    Attributes:
        corpus_dir (PathLike): Path to dataset root.
        subset (str): Subset to prepare (e.g. 'la_dev', 'pa_eval_enroll').
        output_dir (PathLike): Output directory.
        spoof_access (str): 'LA' or 'PA'.
        subsubset (str): Actual sub-part (e.g. 'dev', 'eval').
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
        """Initializes the ASVSpoof2019 preparation class."""
        super().__init__(corpus_dir, output_dir, False, target_sample_freq, num_threads)

        self.subset = subset
        if "la" in self.subset:
            self.spoof_access = "LA"
        else:
            self.spoof_access = "PA"

        self.subsubset = self.subset[3:]
        self.subsubset = re.sub("_enroll", "", self.subsubset)

    @staticmethod
    def dataset_name() -> str:
        """Returns dataset name identifier."""
        return "asvspoof2019"

    @staticmethod
    def add_class_args(parser: ArgumentParser) -> None:
        """Adds dataset-specific CLI arguments."""
        DataPrep.add_class_args(parser)
        parser.add_argument(
            "--subset",
            choices=[
                "la_train",
                "la_dev",
                "la_eval",
                "la_dev_enroll",
                "la_eval_enroll",
                "pa_train",
                "pa_dev",
                "pa_eval",
                "pa_dev_enroll",
                "pa_eval_enroll",
            ],
            help="""if we prepare the data for 
            ["la_train", "la_dev", "la_eval", "la_dev_enroll", "la_eval_enroll", 
            "pa_train", "pa_dev", "pa_eval", "pa_dev_enroll", "pa_eval_enroll"]""",
            required=True,
        )

    def _get_vctk_metadata(self, df_meta):
        """Merges VCTK metadata into the main metadata if available."""
        file_path = (
            self.corpus_dir / f"ASVspoof2019_{self.spoof_access}_VCTK_MetaInfo.tsv"
        )
        if not file_path.is_file():
            df_meta["speaker"] = pd.NA
            return df_meta
        df_meta2 = pd.read_csv(file_path, sep="\t", na_values="-")
        df_meta = pd.merge(
            df_meta, df_meta2, how="left", left_index=True, right_on="ASVspoof_ID"
        )
        df_meta.set_index(df_meta.file, inplace=True)
        rename_cols = {c: c.lower() for c in df_meta2.columns}
        df_meta.rename(columns=rename_cols, inplace=True)
        df_meta.rename(columns={"tts_text": "text"}, inplace=True)

        def vctk_speaker(value):
            if not isinstance(value, str):
                return None
            match = re.match(r"^(p\d+)(?:_|$)", value)
            return f"vctk-{match.group(1)}" if match else None

        df_meta["speaker"] = None
        if self.spoof_access == "LA":
            df_meta["original_tts_vc_target_speaker"] = df_meta["tts_vc_target_speaker"]
            normalized_target = df_meta["tts_vc_target_speaker"].map(vctk_speaker)
            df_meta["tts_vc_target_speaker"] = normalized_target.combine_first(
                df_meta["tts_vc_target_speaker"]
            )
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

    def _get_metadata(self):
        """Parses protocol metadata and returns structured DataFrame."""
        protocol_dir = (
            self.corpus_dir
            / self.spoof_access
            / f"ASVspoof2019_{self.spoof_access}_cm_protocols"
        )
        if self.subsubset == "train":
            file_path = (
                protocol_dir / f"ASVspoof2019.{self.spoof_access}.cm.train.trn.txt"
            )
        else:
            file_path = (
                protocol_dir
                / f"ASVspoof2019.{self.spoof_access}.cm.{self.subsubset}.trl.txt"
            )

        df_meta = pd.read_csv(
            file_path,
            sep=" ",
            header=None,
            names=[
                "asvspoof_speaker",
                "file",
                "environment",
                "spoof_system",
                "spoof_det",
            ],
            na_values="-",
        )
        df_meta.loc[:, "asvspoof_speaker"] = df_meta["asvspoof_speaker"].apply(
            lambda x: f"ASVSpoof2019-{x}"
        )
        df_meta.loc[:, "spoof_access"] = df_meta["spoof_det"].apply(
            lambda x: None if x == "bonafide" else self.spoof_access
        )
        df_meta["language"] = "eng"

        df_meta["vocoder"] = (
            df_meta["spoof_system"].map(ASVSPOOF2019_VOCODERS)
            if self.spoof_access == "LA"
            else None
        )
        df_meta["waveform_generator_type"] = (
            df_meta["spoof_system"].map(
                lambda x: spoof_system_dict[x][1] if x in spoof_system_dict else None
            )
            if self.spoof_access == "LA"
            else None
        )

        def get_ttsvc(x):
            if x in spoof_system_dict:
                return spoof_system_dict[x][0]
            else:
                return None

        df_meta.loc[:, "spoof_method"] = df_meta["spoof_system"].apply(get_ttsvc)
        spoof = df_meta["spoof_det"] == "spoof"
        if self.spoof_access == "PA":
            df_meta.loc[spoof, "spoof_method"] = "replay"
            attack_prefix = "asvspoof2019-pa-"
        else:
            attack_prefix = "asvspoof2019-"
        known_attack = spoof & df_meta["spoof_system"].notna()
        df_meta.loc[known_attack, "spoof_system"] = (
            attack_prefix + df_meta.loc[known_attack, "spoof_system"]
        )
        if self.spoof_access == "LA":
            df_meta["acoustic_system"] = df_meta["spoof_system"].map(ACOUSTIC_SYSTEMS)
        df_meta.set_index(df_meta.file, drop=False, inplace=True)
        df_meta = self._get_vctk_metadata(df_meta)
        return df_meta

    # def make_trials(self, spk_map):
    #     def get_kaldi_segmentid(s):
    #         return f'{spk_map.loc[s, "asvspoof_speaker"]}-{s}'

    def make_trials(self):
        """Generates ASV evaluation trial files.

        Returns:
            Dict[str, Path]: Mapping of trial condition names to their CSV paths.
        """
        trials_file_names = [
            f"ASVspoof2019.{self.spoof_access}.asv.{self.subsubset}.{g}.trl.txt"
            for g in ["gi", "male", "female"]
        ]
        trials_names = ["trials", "trials_male", "trials_female"]

        trials = {}
        dfs = []
        logging.info("making trials")
        for trial_name, file_name in zip(trials_names, trials_file_names):
            file_path = (
                self.corpus_dir
                / self.spoof_access
                / f"ASVspoof2019_{self.spoof_access}_asv_protocols"
                / file_name
            )
            if self.spoof_access == "LA":
                columns = ["modelid", "segmentid", "spoof_det", "targettype"]
            else:
                columns = [
                    "modelid",
                    "segmentid",
                    "environment",
                    "spoof_det",
                    "targettype",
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

            df["segmentid"] = df["segmentid"].apply(lambda x: f"ASVSpoof2019-{x}")
            # if self.use_kaldi_ids:
            #     df["segmentid"] = df["segmentid"].apply(get_kaldi_segmentid)

            if self.spoof_access == "LA":
                df.drop(columns=["spoof_det"], inplace=True)
            else:
                df.drop(columns=["environment", "spoof_det"], inplace=True)
            df.sort_values(by=["modelid", "segmentid"], inplace=True)
            file_path = self.output_dir / f"{trial_name}.csv"
            df.to_csv(file_path, index=False)
            dfs.append(df)
            trials[trial_name] = file_path

        return trials

    def make_enrollments(self):
        """Creates enrollment mapping and segment metadata.

        Returns:
            Tuple[pd.DataFrame, Dict[str, Path]]: (Segment metadata, enrollment CSVs).
        """
        logging.info("making enrollment map")
        enroll_file_names = [
            f"ASVspoof2019.{self.spoof_access}.asv.{self.subsubset}.{g}.trn.txt"
            for g in ["male", "female"]
        ]
        enroll_names = ["enroll_male", "enroll_female"]

        enrollments = {}
        dfs_out = []
        for enroll_name, file_name in zip(enroll_names, enroll_file_names):
            file_path = (
                self.corpus_dir
                / self.spoof_access
                / f"ASVspoof2019_{self.spoof_access}_asv_protocols"
                / file_name
            )
            df_in = pd.read_csv(
                file_path,
                header=None,
                sep=" ",
                names=["modelid", "segmentid"],
            )
            model_ids = []
            segment_ids = []
            file_ids = []
            spks = []
            for _, row in df_in.iterrows():
                model = row["modelid"]
                segments = row["segmentid"].split(",")
                for segment in segments:
                    model_ids.append(model)
                    file_ids.append(segment)
                    if self.spoof_access == "LA":
                        spk = f"ASVSpoof2019-{model}"
                    else:
                        spk = f"ASVSpoof2019-{model[:-4]}"

                    segment = f"ASVSpoof2019-{segment}"
                    # if self.use_kaldi_ids:
                    #     segment = f"{spk}-{segment}"
                    segment_ids.append(segment)
                    spks.append(spk)

            df_out = pd.DataFrame(
                {
                    "modelid": model_ids,
                    "segmentid": segment_ids,
                    "file": file_ids,
                    "asvspoof_speaker": spks,
                }
            )
            df_out.sort_values(by=["modelid", "segmentid"], inplace=True)
            file_path = self.output_dir / f"{enroll_name}.csv"
            df_out.drop(columns=["file", "asvspoof_speaker"]).to_csv(
                file_path, index=False
            )
            enrollments[enroll_name] = file_path
            dfs_out.append(df_out)

        df_out = pd.concat(dfs_out, ignore_index=True)
        df_out.sort_values(by=["modelid", "segmentid"], inplace=True)
        segments = df_out.rename(columns={"segmentid": "id"})[
            ["id", "asvspoof_speaker", "file"]
        ]
        file_path = self.output_dir / "enroll.csv"
        df_out.drop(columns=["file", "asvspoof_speaker"], inplace=True)
        df_out.to_csv(file_path, index=False)
        enrollments["enroll"] = file_path

        segments["spoof_det"] = "bonafide"

        return segments, enrollments

    def _prepare(self):
        """Dispatcher for prepare_enroll or prepare_test based on subset."""
        logging.info(
            "Peparing ASVSpoof 2019 %s corpus_dir:%s -> data_dir:%s",
            self.subset,
            self.corpus_dir,
            self.output_dir,
        )
        if "enroll" in self.subset:
            self.prepare_enroll()
        else:
            self.prepare_test()

    def prepare_enroll(self):
        """Runs the enrollment set preparation."""
        logging.info("getting enrollment data")
        df_meta, enrollments = self.make_enrollments()

        rec_dir = (
            self.corpus_dir
            / self.spoof_access
            / f"ASVspoof2019_{self.spoof_access}_{self.subsubset}"
        )
        logging.info("searching audio files in %s", str(rec_dir))
        rec_files = list(rec_dir.glob("**/*.flac"))
        if not rec_files:
            # symlinks? try glob
            rec_files = [
                Path(f) for f in glob.iglob(f"{rec_dir}/**/*.flac", recursive=True)
            ]

        df_meta.set_index(df_meta.file, inplace=True)
        assert len(rec_files) > 0, "recording files not found"
        rec_files = [f for f in rec_files if f.with_suffix("").name in df_meta.index]
        assert len(rec_files) > 0, "recording files don't match metadata file"
        file_names = [f.with_suffix("").name for f in rec_files]

        rec_ids = [f"ASVSpoof2019-{f}" for f in file_names]
        # if self.use_kaldi_ids:
        #     rec_ids = [
        #             f'{df_meta.loc[f,"id"]}' for f in file_names
        #         ]
        # else:
        #     rec_ids = file_names

        df_meta.drop(columns=["file"], inplace=True)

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
        segments = df_meta
        segments["dataset"] = self.dataset_name()
        segments["corpusid"] = self.dataset_name()
        segments["language"] = "eng"
        segments["original_bandwidth"] = 8000

        segments = SegmentSet(segments)
        segments.sort()

        logging.info("making speaker info file")
        uniq_speakers = np.unique(segments["asvspoof_speaker"])
        speakers = pd.DataFrame(
            {
                "id": uniq_speakers,
            }
        )
        speakers = ClassInfo(speakers)

        logging.info("making spoofing/bonafide info file")
        spoof_det = ClassInfo(pd.DataFrame({"id": ["bonafide", "spoof"]}))

        classes = {"asvspoof_speaker": speakers, "spoof_det": spoof_det}

        logging.info("making dataset")
        classes.update(
            add_component_usage(
                segments,
                vocoder_default=(
                    pd.Series("N", index=segments.index)
                    if self.spoof_access == "PA" or "enroll" in self.subset
                    else segments["spoof_system"].map(
                        {f"asvspoof2019-A{i:02}": "N" for i in (4, 6, 13, 16, 17, 19)}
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
            enrollments=enrollments,
            trials=None,
            sparse_trials=False,
        )
        logging.info("saving dataset at %s", self.output_dir)
        dataset.save(self.output_dir)
        logging.info(
            "datasets containts %d segments, %d speakers", len(segments), len(speakers)
        )

    def prepare_test(self):
        """Runs the evaluation set preparation."""
        logging.info("getting audio meta-data")
        df_meta = self._get_metadata()

        rec_dir = (
            self.corpus_dir
            / self.spoof_access
            / f"ASVspoof2019_{self.spoof_access}_{self.subsubset}"
        )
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
        rec_ids = [f"ASVSpoof2019-{f}" for f in file_names]
        # if self.use_kaldi_ids:
        #     rec_ids = [
        #             f'ASVSpoof2019-{f}' for f in file_names
        #         ]
        # else:
        #     rec_ids = file_names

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
        segments = df_meta
        segments["dataset"] = self.dataset_name()
        segments["corpusid"] = self.dataset_name()
        segments["original_bandwidth"] = 8000
        segments = SegmentSet(segments)
        segments.sort()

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

        logging.info("making vocoder info file")
        vocoder_labels = segments["vocoder"].dropna().unique()

        logging.info("making spoof_system info file")
        spoof_system = ClassInfo(
            pd.DataFrame({"id": segments["spoof_system"].unique()}).dropna()
        )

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
            "spoof_system": spoof_system,
            "spoof_method": spoof_method,
        }
        if len(vocoder_labels):
            classes["vocoder"] = ClassInfo(pd.DataFrame({"id": vocoder_labels}))
        if "acoustic_system" in segments:
            classes["acoustic_system"] = ClassInfo(
                pd.DataFrame({"id": segments["acoustic_system"].dropna().unique()})
            )
        if self.spoof_access == "PA":
            logging.info("making environment info file")
            environment = np.unique(segments["environment"].dropna())
            environment = ClassInfo(pd.DataFrame({"id": environment}))
            classes["environment"] = environment

        if self.subset in ["la_dev", "la_eval", "pa_dev", "pa_eval"]:
            trials = self.make_trials()
        else:
            trials = None

        logging.info("making dataset")
        classes.update(
            add_component_usage(
                segments,
                vocoder_default=(
                    pd.Series("N", index=segments.index)
                    if self.spoof_access == "PA" or "enroll" in self.subset
                    else segments["spoof_system"].map(
                        {f"asvspoof2019-A{i:02}": "N" for i in (4, 6, 13, 16, 17, 19)}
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
