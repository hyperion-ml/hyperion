"""
Copyright 2024 Johns Hopkins University  (Author: Jesus Villalba)
Apache 2.0  (http://www.apache.org/licenses/LICENSE-2.0)
"""

import logging
from enum import Enum
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from jsonargparse import ActionYesNo
from tqdm import tqdm

from ..utils import ClassInfo, EnrollmentMap, HyperDataset, RecordingSet, SegmentSet
from ..utils.misc import PathLike
from .data_prep import DataPrep


class SRE18DataPrep(DataPrep):
    """
    Prepares the SRE18 (LDC2018E46/E51 or LDC2023S03) dataset into structured tables.

    Handles partition-specific behavior for 'enrollment', 'test', and 'unlabeled' data,
    with optional Kaldi-style segment IDs. Can produce enrollment maps and trial files.

    Attributes:
        corpus_dir (PathLike): Path to the dataset root directory.
        subset (str): Subset identifier, e.g., 'cmn2-dev', 'cmn2-eval', or 'vast-eval'.
        partition (str): One of 'enrollment', 'test', or 'unlabeled'.
        output_dir (PathLike): Directory where output tables will be saved.
        use_kaldi_ids (bool): If True, format segment IDs as '<speaker>-<segment>'.
        target_sample_freq (Optional[int]): Target sampling frequency (Hz).
        num_threads (int): Number of threads for parallel audio processing.
    """

    def __init__(
        self,
        corpus_dir: PathLike,
        subset: str,
        partition: str,
        output_dir: PathLike,
        use_kaldi_ids: bool = False,
        target_sample_freq: Optional[int] = None,
        num_threads: int = 10,
    ):
        super().__init__(
            corpus_dir, output_dir, use_kaldi_ids, target_sample_freq, num_threads
        )
        assert (
            partition != "unlabeled" or subset == "cmn2-dev"
        ), "unlabeled partition only available in cmn2-dev"

        self.subset = subset
        self.partition = partition
        # self.use_ldc_langs = use_ldc_langs

    @staticmethod
    def dataset_name() -> str:
        """Returns: Dataset name identifier 'sre18'."""
        return "sre18"

    @staticmethod
    def add_class_args(parser) -> None:
        """Adds CLI arguments specific to SRE18 dataset."""
        DataPrep.add_class_args(parser)
        parser.add_argument(
            "--subset",
            choices=["cmn2-dev", "cmn2-eval", "vast-eval"],
            help="""sre18 subset in [cmn2-dev, cmn2-eval, vast-eval]""",
            required=True,
        )
        parser.add_argument(
            "--partition",
            choices=["unlabeled", "enrollment", "test"],
            help="""sre18 trial side in [unlabeled, enroll, test]""",
            required=True,
        )
        # parser.add_argument(
        #     "--use-ldc-langs",
        #     default=False,
        #     action=ActionYesNo,
        #     help="convert language id to LDC format",
        # )

    def read_segments_metadata(self) -> pd.DataFrame:
        """
        Loads segment metadata and applies necessary filtering and formatting.

        Returns:
            pd.DataFrame: Metadata indexed by segment ID, with speaker, language, gender, etc.
        """

        if self.subset == "vast-eval":
            subset = "eval"
            source_type = "afv"
            corpusid = "vast"
            lang = "ENG"
        else:
            source_type = "cts"
            corpusid = "cmn2"
            lang = "ARA-AEB"
            if self.subset == "cmn2-dev":
                subset = "dev"
            else:
                subset = "eval"

        segments_file = self.corpus_dir / "docs" / f"sre18_{subset}_segment_key.tsv"
        logging.info("loading segment metadata from %s", segments_file)
        df_segs = pd.read_csv(segments_file, sep="\t")
        df_segs.rename(
            columns={
                "segmentid": "id",
                "subjectid": "speaker",
                "data_source": "corpusid",
            },
            inplace=True,
        )
        df_segs = df_segs.loc[
            (df_segs["partition"] == self.partition) & (df_segs["corpusid"] == corpusid)
        ]

        if self.partition == "unlabeled":
            df_segs["speaker"] = pd.NA
        else:
            df_segs["gender"] = df_segs["gender"].apply(
                lambda x: "m" if x == "male" else "f"
            )
            df_segs["speaker"] = df_segs["speaker"].astype(str)

        df_segs["language"] = lang
        df_segs["source_type"] = source_type
        df_segs["filename"] = df_segs["id"]
        df_segs["dataset"] = self.dataset_name()
        if self.use_kaldi_ids:
            df_segs["id"] = df_segs[["speaker", "id"]].apply(
                lambda row: "-".join(row.values.astype(str)), axis=1
            )
        df_segs.set_index("id", drop=False, inplace=True)
        return df_segs

    def make_recording_set(self, df_segs: pd.DataFrame) -> RecordingSet:
        """
        Builds a RecordingSet from segment metadata.

        Args:
            df_segs (pd.DataFrame): Segment metadata.

        Returns:
            RecordingSet: Set of recording paths and durations.
        """

        logging.info("making RecordingSet")
        wav_dir = self.corpus_dir / "data" / self.partition

        df_recs = df_segs[["id"]].copy()
        corpusid = df_segs["corpusid"].values[0]
        if corpusid == "cmn2":
            df_recs["storage_path"] = df_segs["filename"].apply(
                lambda x: f"sph2pipe -f wav -p -c 1 {wav_dir / x} |"
            )
            df_recs["sample_freq"] = 8000
        else:
            df_recs["storage_path"] = df_segs["filename"].apply(
                lambda x: str(wav_dir / x)
            )
            df_recs["sample_freq"] = 16000

        if self.target_sample_freq is not None:
            df_recs["target_sample_freq"] = self.target_sample_freq

        recordings = RecordingSet(df_recs)
        recordings.get_durations(self.num_threads)
        return recordings

    def make_class_infos(self, df_segs: pd.DataFrame) -> dict[str, ClassInfo]:
        """
        Constructs class-level tables for speaker, language, gender, and source type.

        Args:
            df_segs (pd.DataFrame): Segment metadata.

        Returns:
            dict[str, ClassInfo]: Dictionary of ClassInfo objects.
        """
        logging.info("making ClassInfos")
        df_segs = df_segs.reset_index(drop=True)
        df_spks = df_segs[["speaker", "gender"]].drop_duplicates()
        df_spks.rename(columns={"speaker": "id"}, inplace=True)
        df_spks.sort_values(by="id", inplace=True)
        speakers = ClassInfo(df_spks)

        df_langs = df_segs[["language"]].drop_duplicates()
        df_langs.rename(columns={"language": "id"}, inplace=True)
        df_langs.sort_values(by="id", inplace=True)
        languages = ClassInfo(df_langs)

        df_source = df_segs[["source_type"]].drop_duplicates()
        df_source.rename(columns={"source_type": "id"}, inplace=True)
        df_source.sort_values(by="id", inplace=True)
        sources = ClassInfo(df_source)

        genders = ClassInfo(pd.DataFrame({"id": ["m", "f"]}))
        return {
            "speaker": speakers,
            "language": languages,
            "source_type": sources,
            "gender": genders,
        }

    def make_enrollments(self, df_segs: pd.DataFrame) -> dict[str, EnrollmentMap]:
        """
        Builds enrollment map based on enrollment metadata.

        Args:
            df_segs (pd.DataFrame): Segment metadata.

        Returns:
            dict[str, EnrollmentMap]: Enrollment map with segment IDs.
        """
        logging.info("making Enrollment")
        if "dev" in self.subset:
            subset = "dev"
        else:
            subset = "eval"
        enroll_file = self.corpus_dir / "docs" / f"sre18_{subset}_enrollment.tsv"
        df_enr = pd.read_csv(enroll_file, sep="\t")
        df_enr = df_enr[df_enr["segmentid"].isin(df_segs["id"])]
        if self.use_kaldi_ids:
            df_enr["speaker"] = [
                df_segs.loc[df_segs["filename"] == s, "speaker"].values[0]
                for s in df_enr["segmentid"].values
            ]
            df_enr["segmentid"] = (
                df_enr["speaker"].astype(str) + "-" + df_enr["segmentid"]
            )
            df_enr.drop(columns=["speaker"], inplace=True)

        assert df_segs["id"].isin(df_enr["segmentid"]).all()
        return {"enrollment": EnrollmentMap(df_enr)}

    def make_trials(self, df_segs: pd.DataFrame) -> dict[str, Path]:
        """
        Generates trial files and condition-specific versions (gender, language, etc.).

        Args:
            df_segs (pd.DataFrame): Segment metadata.

        Returns:
            dict[str, Path]: Mapping of trial condition names to file paths.
        """
        logging.info("making Trials")
        if "dev" in self.subset:
            subset = "dev"
        else:
            subset = "eval"
        trial_file = self.corpus_dir / "docs" / f"sre18_{subset}_trial_key.tsv"

        df_trial = pd.read_csv(trial_file, sep="\t")
        corpusid = df_segs["corpusid"].values[0]
        df_trial = df_trial[df_trial["data_source"] == corpusid]
        if self.use_kaldi_ids:
            df_trial["speaker"] = [
                df_segs.loc[df_segs["filename"] == s, "speaker"].values[0]
                for s in df_trial["segmentid"].values
            ]
            df_trial["segmentid"] = (
                df_trial["speaker"].astype(str) + "-" + df_trial["segmentid"]
            )
            df_trial.drop(columns=["speaker"], inplace=True)

        output_file = self.output_dir / "trials.tsv"
        df_trial.to_csv(output_file, sep="\t", index=False)
        trials = {"trials": output_file}

        attributes = {
            "num_enroll_segs": [1, 3],
            "phone_num_match": ["Y", "N"],
            "gender": ["male", "female"],
        }
        if corpusid == "cmn2":
            attributes["source_type"] = ["pstn", "voip"]

        for att_name, att_vals in attributes.items():
            for val in att_vals:
                file_name = f"trials_{att_name}_{val}"
                output_file = self.output_dir / f"{file_name}.tsv"
                df_trials_cond = df_trial.loc[
                    df_trial[att_name] == val, ["modelid", "segmentid", "targettype"]
                ]
                df_trials_cond.to_csv(output_file, sep="\t", index=False)
                trials[file_name] = output_file

        return trials

    def _prepare(self) -> None:
        """
        Executes the full SRE18 data preparation pipeline:
        - Loads segment metadata
        - Builds recording and segment sets
        - Creates trial and enrollment files
        - Saves complete HyperDataset to output_dir
        """
        logging.info(
            "Peparing SRE18 %s %s corpus_dir: %s -> data_dir: %s",
            self.subset,
            self.partition,
            self.corpus_dir,
            self.output_dir,
        )
        df_segs = self.read_segments_metadata()
        recs = self.make_recording_set(df_segs)
        df_segs["duration"] = recs.loc[df_segs["id"], "duration"].values
        df_segs["original_bandwidth"] = 4000

        classes = self.make_class_infos(df_segs)

        enrollments = None
        trials = None
        if self.partition == "enrollment":
            enrollments = self.make_enrollments(df_segs)
        elif self.partition == "test":
            trials = self.make_trials(df_segs)

        df_segs.drop(columns=["filename"], inplace=True)
        segments = SegmentSet(df_segs)

        logging.info("making dataset")
        dataset = HyperDataset(
            segments,
            classes,
            recordings=recs,
            enrollments=enrollments,
            trials=trials,
            sparse_trials=False,
        )
        logging.info("saving dataset at %s", self.output_dir)
        dataset.save(self.output_dir)
        dataset.describe()
