from pathlib import Path

import pytest

from hyperion.data_prep.sre19_cts import SRE19CTSDataPrep


def test_sre19_cts_rejects_unavailable_unlabeled_partition(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="does not contain an unlabeled partition"):
        SRE19CTSDataPrep(
            corpus_dir=tmp_path / "corpus",
            partition="unlabeled",
            output_dir=tmp_path / "out",
        )


def test_sre19_cts_rejects_missing_metadata_partition(tmp_path: Path) -> None:
    docs_dir = tmp_path / "corpus" / "docs"
    docs_dir.mkdir(parents=True)
    (docs_dir / "sre19_cts_challenge_segment_key.tsv").write_text(
        "segmentid\tsubjectid\tgender\tsource_type\tpartition\n"
        "segment-1\tspeaker-1\tfemale\tpstn\ttest\n",
        encoding="utf-8",
    )
    prep = SRE19CTSDataPrep(
        corpus_dir=tmp_path / "corpus",
        partition="enrollment",
        output_dir=tmp_path / "out",
    )

    with pytest.raises(ValueError, match="No SRE19 CTS segments found"):
        prep.read_segments_metadata()
