#!/usr/bin/env python
"""
Copyright 2024 Johns Hopkins University  (Author: Jesus Villalba)
Apache 2.0  (http://www.apache.org/licenses/LICENSE-2.0)
"""

import logging
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from jsonargparse import ArgumentParser, namespace_to_dict

from hyperion.hyp_defs import config_logger
from hyperion.utils import SegmentSet


def add_lang_to_segments(segments_file: str, score_file: str) -> None:
    """Update segment languages from the current LID scores.

    Args:
        segments_file: Segment table to update.
        score_file: LID scores keyed by segment ID.
    """
    segments_file = Path(segments_file)
    score_file = Path(score_file)
    bk_file = segments_file.with_suffix(segments_file.suffix + ".bk")

    sep = "\t" if score_file.suffix == ".tsv" else ","
    scores = pd.read_csv(score_file, sep=sep, dtype={"id": str}).set_index(
        "id", verify_integrity=True
    )
    segments = SegmentSet.load(segments_file)
    scores = scores.loc[segments["id"]]
    score_values = scores.to_numpy(dtype=float)
    if not len(scores.columns) or not np.isfinite(score_values).all():
        raise ValueError(f"Invalid LID scores in {score_file}")
    segments["language"] = scores.columns.to_numpy()[score_values.argmax(axis=1)]

    with TemporaryDirectory(dir=segments_file.parent) as tmp_dir:
        output_file = Path(tmp_dir) / segments_file.name
        segments.save(output_file)
        shutil.copymode(segments_file, output_file)
        # Preserve the first input and publish the new table only after writing it.
        try:
            bk_file.hardlink_to(segments_file)
        except FileExistsError:
            pass
        output_file.replace(segments_file)


def main() -> None:
    parser = ArgumentParser(
        description="Adds language column to segments file from lang id"
    )
    parser.add_argument("--segments-file", required=True)
    parser.add_argument("--score-file", required=True)

    parser.add_argument(
        "-v", "--verbose", dest="verbose", default=1, choices=[0, 1, 2, 3], type=int
    )
    args = parser.parse_args()
    config_logger(args.verbose)
    logging.debug(args)
    del args["verbose"]

    add_lang_to_segments(**namespace_to_dict(args))


if __name__ == "__main__":
    main()
