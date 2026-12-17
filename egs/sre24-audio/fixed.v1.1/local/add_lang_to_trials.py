#!/usr/bin/env python
"""
Copyright 2024 Johns Hopkins University  (Author: Jesus Villalba)
Apache 2.0  (http://www.apache.org/licenses/LICENSE-2.0)
"""

import logging
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from jsonargparse import ArgumentParser, namespace_to_dict

from hyperion.data_prep.sre24 import LangTrialCond
from hyperion.hyp_defs import config_logger
from hyperion.utils import EnrollmentMap, SegmentSet


def add_lang_to_trials(
    enroll_map_file: str,
    enroll_segments_file: str,
    test_segments_file: str,
    ndx_file: str,
    output_file: str,
) -> None:
    """Write trial language annotations to a separate trial table.

    Args:
        enroll_map_file: Enrollment model to segment mapping.
        enroll_segments_file: Segment table with enrollment languages.
        test_segments_file: Segment table with test languages.
        ndx_file: Original trial table.
        output_file: Destination for the annotated trial table.
    """
    ndx_file = Path(ndx_file)
    output_file = Path(output_file)
    if output_file.resolve() == ndx_file.resolve():
        raise ValueError("The annotated output must differ from the input trial table")

    sep = "\t" if ndx_file.suffix == ".tsv" else ","
    df_trials = pd.read_csv(ndx_file, sep=sep, dtype={"modelid": str, "segmentid": str})

    enroll_map = EnrollmentMap.load(enroll_map_file)
    enroll_segments = SegmentSet.load(enroll_segments_file)
    test_segments = SegmentSet.load(test_segments_file)

    enrollment_languages = (
        enroll_map["segmentid"].astype(str).map(enroll_segments["language"])
    )
    if enrollment_languages.isna().any():
        raise ValueError(
            f"Missing enrollment segment languages in {enroll_segments_file}"
        )
    model_languages = enrollment_languages.groupby(level="id").agg(enrollment_language)
    df_trials["test_language"] = df_trials["segmentid"].map(test_segments["language"])
    df_trials["enroll_language"] = df_trials["modelid"].map(model_languages)
    if df_trials[["test_language", "enroll_language"]].isna().any().any():
        raise ValueError(
            f"Missing enrollment or test languages for trials in {ndx_file}"
        )
    df_trials["language_match"] = (
        df_trials["enroll_language"]
        .eq(df_trials["test_language"])
        .map({True: "Y", False: "N"})
    )

    df_trials["language"] = df_trials.apply(
        lambda x: LangTrialCond.get_trial_cond(
            x.enroll_language, x.test_language
        ).value,
        axis=1,
    )
    output_sep = "\t" if output_file.suffix == ".tsv" else ","
    with TemporaryDirectory(dir=output_file.parent) as tmp_dir:
        tmp_file = Path(tmp_dir) / output_file.name
        df_trials.to_csv(tmp_file, sep=output_sep, index=False)
        shutil.copymode(ndx_file, tmp_file)
        tmp_file.replace(output_file)


def enrollment_language(languages: pd.Series) -> str:
    """Choose the unique most frequent language, with Arabic as the fallback.

    Args:
        languages: Language predictions for one enrollment model.

    Returns:
        The model's language label.
    """
    modes = languages.mode()
    if len(modes) == 1 and modes.iloc[0] in {"ARA", "ENG", "FRA"}:
        return modes.iloc[0]
    return "ARA"


def main() -> None:
    parser = ArgumentParser(
        description="Adds language to trials files",
    )
    parser.add_argument("--enroll-map-file", required=True)
    parser.add_argument("--enroll-segments-file", required=True)
    parser.add_argument("--test-segments-file", required=True)
    parser.add_argument("--ndx-file", required=True)
    parser.add_argument("--output-file", required=True)

    parser.add_argument(
        "-v", "--verbose", dest="verbose", default=1, choices=[0, 1, 2, 3], type=int
    )
    args = parser.parse_args()
    config_logger(args.verbose)
    logging.debug(args)
    del args["verbose"]

    add_lang_to_trials(**namespace_to_dict(args))


if __name__ == "__main__":
    main()
