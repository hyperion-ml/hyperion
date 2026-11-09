"""
Copyright 2024 Johns Hopkins University  (Author: Jesus Villalba)
Apache 2.0  (http://www.apache.org/licenses/LICENSE-2.0)
"""

import logging
from enum import Enum
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
from jsonargparse import ActionYesNo
from tqdm import tqdm

from ..utils import (
    ClassInfo,
    EnrollmentMap,
    HyperDataset,
    ImageSet,
    RecordingSet,
    SegmentSet,
    VideoSet,
)
from ..utils.misc import PathLike
from .data_prep import DataPrep


class LangTrialCond(str, Enum):
    ENG_ENG = "ENG_ENG"
    ENG_CMN = "ENG_CMN"
    ENG_YUE = "ENG_YUE"
    CMN_CMN = "CMN_CMN"
    CMN_YUE = "CMN_YUE"
    YUE_YUE = "YUE_YUE"
    OTHER_OTHER = "OTHER_OTHER"
    OTHER_ENG = "OTHER_ENG"
    OTHER_CMN = "OTHER_CMN"
    OTHER_YUE = "OTHER_YUE"

    @staticmethod
    def choices():
        return [o.value for o in LangTrialCond]

    @staticmethod
    def is_eng(val):
        if val in ["ENG", "USE", "english"]:
            return True
        return False

    @staticmethod
    def get_side_cond(val):
        if val in ["ENG", "USE", "english"]:
            return "ENG"
        if val in ["YUE", "cantonese"]:
            return "YUE"
        if val in ["CMN", "mandarin"]:
            return "CMN"

        return "OTHER"

    @staticmethod
    def get_trial_cond(enr, test):
        enr = LangTrialCond.get_side_cond(enr)
        test = LangTrialCond.get_side_cond(test)
        trial = enr + "_" + test
        try:
            return LangTrialCond[trial]
        except:
            trial = test + "_" + enr
            return LangTrialCond[trial]


class SourceTrialCond(str, Enum):
    CTS_CTS = "CTS_CTS"
    CTS_AFV = "CTS_AFV"
    AFV_AFV = "AFV_AFV"

    @staticmethod
    def choices():
        return [o.value for o in SourceTrialCond]

    @staticmethod
    def get_trial_cond(enr, test):
        trial = enr.upper() + "_" + test.upper()
        try:
            return SourceTrialCond[trial]
        except:
            trial = test.upper() + "_" + enr.upper()
            return SourceTrialCond[trial]


class SRE21DataPrep(DataPrep):
    """
    Prepares the SRE21 Audio/Visual dataset into structured tables (HyperDataset).

    Handles segment partitioning, Kaldi-ID formatting, audio/video/image manifest building,
    trial filtering, and class info extraction for multiple modalities and splits.

    Attributes:
        corpus_dir: Root directory of the SRE21 dataset.
        modality: One of "audio", "visual", or "audio-visual".
        subset: Either "dev" or "eval".
        partition: "enrollment" or "test".
        output_dir: Destination for processed dataset.
        use_kaldi_ids: If True, formats IDs as <speaker>-<segment>.
        target_sample_freq: Optional sample rate to resample audio.
        with_videos: Whether to prepare video metadata (if available).
        num_threads: Number of threads for audio/video metadata processing.
        use_ldc_langs: Normalize language names to LDC codes (e.g., ENG, YUE).
    """

    def __init__(
        self,
        corpus_dir: PathLike,
        modality: str,
        subset: str,
        partition: str,
        output_dir: PathLike,
        use_kaldi_ids: bool = False,
        target_sample_freq: Optional[int] = None,
        with_videos: bool = False,
        num_threads: int = 10,
        use_ldc_langs: bool = False,
    ):
        if modality == "audio-visual" and partition == "enrollment":
            raise ValueError(
                "SRE21 has no combined audio-visual enrollment partition; "
                "prepare audio and visual enrollments separately."
            )
        super().__init__(
            corpus_dir, output_dir, use_kaldi_ids, target_sample_freq, num_threads
        )
        self.modality = modality
        self.subset = subset
        self.partition = partition
        self.use_ldc_langs = use_ldc_langs
        self.with_videos = with_videos

    @staticmethod
    def dataset_name() -> str:
        """Returns the dataset identifier string: 'sre21'."""
        return "sre21"

    @staticmethod
    def add_class_args(parser) -> None:
        """
        Adds SRE21-specific arguments to a CLI parser.
        """
        DataPrep.add_class_args(parser)
        parser.add_argument(
            "--modality",
            default="audio",
            choices=["audio", "visual", "audio-visual"],
            help="audio, visual, audio-visual",
        )
        parser.add_argument(
            "--subset",
            choices=["dev", "eval"],
            help="""sre21 subset in [dev, eval]""",
            required=True,
        )
        parser.add_argument(
            "--partition",
            choices=["enrollment", "test"],
            help="""sre21 trial side in [enroll, test]""",
            required=True,
        )
        parser.add_argument(
            "--use-ldc-langs",
            default=False,
            action=ActionYesNo,
            help="convert language id to LDC format",
        )
        parser.add_argument(
            "--with-videos",
            default=False,
            action=ActionYesNo,
            help="""prepare video manifest""",
        )

    def read_segments_metadata(self) -> pd.DataFrame:
        """
        Loads and filters segment metadata for the given partition and modality.

        Returns:
            pd.DataFrame: Filtered and normalized segment metadata.
        """
        segments_file = (
            self.corpus_dir / "docs" / f"sre21_{self.subset}_segment_key.tsv"
        )
        logging.info("loading segment metadata from %s", segments_file)
        df_segs = pd.read_csv(segments_file, sep="\t")
        df_segs.rename(
            columns={"segmentid": "id", "subjectid": "speaker"},
            inplace=True,
        )
        df_segs["gender"] = df_segs["gender"].apply(
            lambda x: "m" if x == "male" else "f"
        )
        df_segs["speaker"] = df_segs["speaker"].astype(str)
        df_segs = df_segs.loc[df_segs["partition"] == self.partition]
        if self.partition == "enrollment":
            jpg = df_segs["id"].str.match(r".*\.jpg$")
            if self.modality in ["audio", "audio-visual"]:
                df_segs = df_segs.loc[~jpg]
            else:
                df_segs = df_segs.loc[jpg]
        else:
            # mp4 = df_segs["filename"].apply(lambda x: x[-3:] != "mp4")
            mp4 = df_segs["id"].str.match(r".*\.mp4$")
            if self.modality == "audio":
                df_segs = df_segs.loc[~mp4]
            elif self.modality in ["visual", "audio-visual"]:
                df_segs = df_segs.loc[mp4]
                df_segs["source_type"] = "afv"

        if self.use_ldc_langs:
            df_segs.replace({"language": "english"}, {"language": "ENG"}, inplace=True)
            df_segs.replace(
                {"language": "cantonese"}, {"language": "YUE"}, inplace=True
            )
            df_segs.replace({"language": "mandarin"}, {"language": "CMN"}, inplace=True)

        # df_segs.loc[df_segs["id"].str.match(r".*\.mp4$"), "source_type"] = "afv"
        df_segs["filename"] = df_segs["id"]
        df_segs["dataset"] = self.dataset_name()
        df_segs["corpusid"] = "we_can_talk"
        df_segs["original_bandwidth"] = df_segs["source_type"].apply(
            lambda x: 4000 if x == "cts" else 8000
        )
        if self.use_kaldi_ids:
            df_segs["id"] = df_segs[["speaker", "id"]].apply(
                lambda row: "-".join(row.values.astype(str)), axis=1
            )
        df_segs.set_index("id", drop=False, inplace=True)
        return df_segs

    def make_recording_set(self, df_segs: pd.DataFrame) -> RecordingSet:
        """
        Constructs the RecordingSet from segment metadata for audio or video recordings.

        Args:
            df_segs: DataFrame containing filtered segment metadata.

        Returns:
            RecordingSet: Table with ID, path, sample rate, and optional resampling settings.
        """
        logging.info("making RecordingSet")
        if self.modality == "audio":
            wav_dir = self.corpus_dir / "data" / "audio" / self.partition
        else:
            wav_dir = self.corpus_dir / "data" / "video" / self.partition

        df_recs = df_segs[["id"]].copy()
        if self.modality == "audio":
            cts_idx = df_segs["source_type"] == "cts"
            df_recs.loc[cts_idx, "storage_path"] = df_segs.loc[
                cts_idx, "filename"
            ].apply(lambda x: f"sph2pipe -f wav -p -c 1 {wav_dir / x} |")
            df_recs.loc[~cts_idx, "storage_path"] = df_segs.loc[
                ~cts_idx, "filename"
            ].apply(lambda x: str(wav_dir / x))
            df_recs.loc[cts_idx, "sample_freq"] = 8000
            df_recs.loc[~cts_idx, "sample_freq"] = 16000
            if self.target_sample_freq is not None:
                df_recs["target_sample_freq"] = self.target_sample_freq
        else:
            if self.target_sample_freq is not None:
                ar_opt = f"-ar {self.target_sample_freq} "
                df_recs["sample_freq"] = self.target_sample_freq
            else:
                ar_opt = ""
                df_recs["sample_freq"] = 44100
            df_recs["storage_path"] = df_segs["filename"].apply(
                lambda x: f"ffmpeg -v 8 -i {wav_dir/x} -vn {ar_opt}-ac 1 -f wav - |"
            )

        recordings = RecordingSet(df_recs)
        recordings.get_durations(self.num_threads)
        return recordings

    def make_image_set(self, df_segs: pd.DataFrame) -> ImageSet:
        """
        Constructs an ImageSet from visual segment metadata.

        Args:
            df_segs: Segment metadata containing image filenames.

        Returns:
            ImageSet: Table of image IDs and paths.
        """
        logging.info("making ImageSet")

        img_dir = self.corpus_dir / "data" / "image" / self.partition
        df_imgs = df_segs[["id"]].copy()
        df_imgs["storage_path"] = df_segs["filename"].apply(lambda x: f"{img_dir/x}")

        images = ImageSet(df_imgs)
        return images

    def make_video_set(self, df_segs: pd.DataFrame) -> VideoSet:
        """
        Constructs a VideoSet from video segment metadata.

        Args:
            df_segs: Segment metadata containing video filenames.

        Returns:
            VideoSet: Table of video IDs and paths with optional sample rate.
        """
        logging.info("making VideoSet")
        vid_dir = self.corpus_dir / "data" / "video" / self.partition

        df_vids = df_segs[["id"]].copy()
        df_vids["sample_freq"] = 44100
        df_vids["storage_path"] = df_segs["filename"].apply(lambda x: f"{vid_dir/x}")

        if self.target_sample_freq is not None:
            df_vids["target_sample_freq"] = self.target_sample_freq

        videos = VideoSet(df_vids)
        videos.get_metadata(self.num_threads)
        return videos

    def make_class_infos(self, df_segs: pd.DataFrame) -> Dict[str, ClassInfo]:
        """
        Constructs class label tables for speaker, gender, language, and source type.

        Args:
            df_segs: Segment metadata.

        Returns:
            Dict[str, ClassInfo]: Dictionary of class info tables.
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

    def make_enrollments(self, df_segs: pd.DataFrame) -> Dict[str, EnrollmentMap]:
        """
        Builds an EnrollmentMap depending on the modality.

        Args:
            df_segs: Segment metadata.

        Returns:
            Dictionary containing the EnrollmentMap under the key 'enrollment'.
        """
        logging.info("Building enrollment map")
        if self.modality in ["audio", "audio-visual"]:
            enroll_file = (
                self.corpus_dir / "docs" / f"sre21_audio_{self.subset}_enrollment.tsv"
            )
            df_enr = pd.read_csv(enroll_file, sep="\t")
            if self.use_kaldi_ids:
                df_enr["speaker"] = [
                    df_segs.loc[df_segs["filename"] == s, "speaker"]
                    for s in df_enr["segmentid"].values
                ]
                df_enr["segmentid"] = (
                    df_enr["speaker"].astype(str) + "-" + df_enr["segmentid"]
                )
                df_enr.drop(columns=["speaker"], inplace=True)

            assert df_segs["id"].isin(df_enr["segmentid"]).all()
            return {"enrollment": EnrollmentMap(df_enr)}

        if self.modality == "visual":
            key_file = (
                self.corpus_dir / "docs" / f"sre21_visual_{self.subset}_trial_key.tsv"
            )
            df_key = pd.read_csv(key_file, sep="\t")
            ids = np.unique(df_key["imageid"])
            df_enr = pd.DataFrame({"id": ids, "segmentid": ids})
            return {"enrollment": EnrollmentMap(df_enr)}

    def _get_enroll_conds(self) -> pd.DataFrame:
        """
        Retrieves per-enrollment model conditions (language, source_type).

        Returns:
            DataFrame with index=modelid and columns=['language', 'source_type'].
        """
        # we read the segments again to get extra conditions
        partition = self.partition
        self.partition = "enrollment"
        df_segs = self.read_segments_metadata()
        self.partition = partition
        enr_map = self.make_enrollments(df_segs)["enrollment"]
        modelids = enr_map["id"].unique()
        langs = []
        sources = []
        for modelid in modelids:
            seg_id = enr_map.loc[modelid, "segmentid"]
            if not isinstance(seg_id, str):
                seg_id = seg_id.values[0]

            lang = df_segs.loc[seg_id, "language"]
            source = df_segs.loc[seg_id, "source_type"]
            langs.append(lang)
            sources.append(source)

        df_enr_conds = pd.DataFrame(
            {"id": modelids, "language": langs, "source_type": sources}
        )
        df_enr_conds.set_index("id", inplace=True)
        return df_enr_conds

    def _get_extra_trial_conds(
        self, df_trial: pd.DataFrame, df_segs: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Adds 'language' and 'source_type' trial conditions to each trial row.

        Args:
            df_trial: DataFrame of trial keys (modelid, segmentid, targettype).
            df_segs: Segment metadata table.

        Returns:
            DataFrame with added columns: 'language', 'source_type'.
        """
        df_enr = self._get_enroll_conds()
        logging.info("iterating to get extra trial conditions")
        for i, row in tqdm(df_trial.iterrows(), total=len(df_trial)):
            modelid = row["modelid"]
            segid = row["segmentid"]
            lang_cond = LangTrialCond.get_trial_cond(
                df_enr.loc[modelid, "language"], df_segs.loc[segid, "language"]
            )
            source_cond = SourceTrialCond.get_trial_cond(
                df_enr.loc[modelid, "source_type"],
                df_segs.loc[segid, "source_type"],
            )
            df_trial.loc[i, "language"] = lang_cond
            df_trial.loc[i, "source_type"] = source_cond

        return df_trial

    def make_trials(self, df_segs: pd.DataFrame) -> Dict[str, Path]:
        """
        Builds trial files and condition-specific splits for SRE21.

        Args:
            df_segs: Segment metadata.

        Returns:
            Dictionary mapping trial name keys to file paths.
        """
        logging.info("making Trials")
        trial_file = (
            self.corpus_dir
            / "docs"
            / f"sre21_{self.modality}_{self.subset}_trial_key.tsv"
        )

        df_trial = pd.read_csv(trial_file, sep="\t")
        if self.modality == "visual":
            df_trial.rename(columns={"imageid": "modelid"}, inplace=True)

        if self.use_kaldi_ids:
            df_trial["speaker"] = [
                df_segs.loc[df_segs["filename"] == s, "speaker"]
                for s in df_trial["segmentid"].values
            ]
            df_trial["segmentid"] = (
                df_trial["speaker"].astype(str) + "-" + df_trial["segmentid"]
            )
            df_trial.drop(columns=["speaker"], inplace=True)

        output_file = self.output_dir / "trials.tsv"
        df_trial.to_csv(output_file, sep="\t", index=False)
        trials = {"trials": output_file}

        if self.modality == "visual":
            attributes = {
                "gender": ["male", "female"],
            }
        else:
            logging.info("getting extra trial conditions")
            df_trial = self._get_extra_trial_conds(df_trial, df_segs)
            output_file = self.output_dir / "trials_ext.tsv"
            df_trial.to_csv(output_file, sep="\t", index=False)
            trials["trials_ext"] = output_file
            attributes = {
                "num_enroll_segs": [1, 3],
                "phone_num_match": ["Y", "N"],
                "gender": ["male", "female"],
                "source_type_match": ["Y", "N"],
                "language_match": ["N", "Y"],
                "language": LangTrialCond.choices(),
                "source_type": SourceTrialCond.choices(),
            }

        logging.info("creating single condition trials")
        for att_name, att_vals in attributes.items():
            for val in att_vals:
                file_name = f"trials_{att_name}_{val}"
                output_file = self.output_dir / f"{file_name}.tsv"
                if att_name == "phone_num_match" and val == "Y":
                    df_trials_cond = df_trial.loc[
                        (df_trial[att_name] == "Y")
                        | (
                            (df_trial[att_name] == "N")
                            & (df_trial["targettype"] == "nontarget")
                        ),
                        ["modelid", "segmentid", "targettype"],
                    ]
                else:
                    df_trials_cond = df_trial.loc[
                        df_trial[att_name] == val,
                        ["modelid", "segmentid", "targettype"],
                    ]
                if len(df_trials_cond) == 0:
                    continue
                df_trials_cond.to_csv(output_file, sep="\t", index=False)
                trials[file_name] = output_file

        # common partitions
        logging.info("creating conditions condition trials")
        if self.modality == "audio":
            for gender in attributes["gender"]:
                for source_match in attributes["source_type_match"]:
                    for language_match in attributes["language_match"]:
                        for phone_num_match in attributes["phone_num_match"]:
                            file_name = f"trials_gender_{gender}_source_type_match_{source_match}_language_match_{language_match}_phone_num_match_{phone_num_match}"
                            output_file = self.output_dir / f"{file_name}.tsv"
                            df_trials_cond = df_trial.loc[
                                (df_trial["gender"] == gender)
                                & (df_trial["source_type_match"] == source_match)
                                & (df_trial["language_match"] == language_match)
                                & (
                                    (df_trial["phone_num_match"] == phone_num_match)
                                    | (
                                        (df_trial["phone_num_match"] != phone_num_match)
                                        & (df_trial["phone_num_match"] == "N")
                                        & (df_trial["targettype"] == "nontarget")
                                    )
                                )
                            ]
                            if len(df_trials_cond) == 0:
                                print(
                                    df_trials_cond,
                                    np.sum(df_trial["gender"] == gender),
                                    np.sum(
                                        df_trial["source_type_match"] == source_match
                                    ),
                                    np.sum(
                                        df_trial["language_match"] == language_match
                                    ),
                                    flush=True,
                                )
                                continue
                            df_trials_cond.to_csv(output_file, sep="\t", index=False)
                            trials[file_name] = output_file

        elif self.modality == "audio-visual":
            for gender in attributes["gender"]:
                for source_match in attributes["source_type_match"]:
                    for language_match in attributes["language_match"]:
                        file_name = f"trials_gender_{gender}_source_type_match_{source_match}_language_match_{language_match}"
                        output_file = self.output_dir / f"{file_name}.tsv"
                        df_trials_cond = df_trial.loc[
                            (df_trial["gender"] == gender)
                            & (df_trial["source_type_match"] == source_match)
                            & (df_trial["language_match"] == language_match)
                        ]
                        if len(df_trials_cond) == 0:
                            continue
                        df_trials_cond.to_csv(output_file, sep="\t", index=False)
                        trials[file_name] = output_file

        return trials

    def _prepare(self) -> None:
        """
        Executes the full SRE21 data preparation workflow:
        - Loads segment metadata
        - Filters by partition and modality
        - Builds segment/recording/image/video sets
        - Generates enrollment maps and trials
        - Saves HyperDataset to output_dir
        """
        logging.info(
            "Peparing SRE21 %s %s %s corpus_dir: %s -> data_dir: %s",
            self.modality,
            self.subset,
            self.partition,
            self.corpus_dir,
            self.output_dir,
        )
        df_segs = self.read_segments_metadata()
        recs = None
        imgs = None
        vids = None
        if self.modality != "visual":
            recs = self.make_recording_set(df_segs)
            df_segs["duration"] = recs.loc[df_segs["id"], "duration"].values

        if self.modality != "audio":
            if self.partition == "enrollment":
                imgs = self.make_image_set(df_segs)
            elif self.with_videos:
                vids = self.make_video_set(df_segs)

        classes = self.make_class_infos(df_segs)

        if self.partition == "enrollment":
            enrollments = self.make_enrollments(df_segs)
            trials = None
        else:
            enrollments = None
            trials = self.make_trials(df_segs)

        df_segs.drop(columns=["filename"], inplace=True)
        segments = SegmentSet(df_segs)

        logging.info("making dataset")
        dataset = HyperDataset(
            segments,
            classes,
            recordings=recs,
            images=imgs,
            videos=vids,
            enrollments=enrollments,
            trials=trials,
            sparse_trials=False,
        )
        logging.info("saving dataset at %s", self.output_dir)
        dataset.save(self.output_dir)
        dataset.describe()
