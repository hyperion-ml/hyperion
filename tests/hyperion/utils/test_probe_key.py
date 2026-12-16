from pathlib import Path

import pandas as pd
import pytest
import yaml

from hyperion.utils import EnrollmentMap, HyperDataset, ProbeKey, SegmentSet


@pytest.fixture
def probes() -> ProbeKey:
    return ProbeKey(
        pd.DataFrame({"segmentid": ["001", "002", "003"], "modelid": ["NA", "", "01"]})
    )


def test_probe_key_preserves_labels_and_probe_order(
    tmp_path: Path, probes: ProbeKey
) -> None:
    path = tmp_path / "probes.csv"
    probes.save(path)
    assert path.read_text().splitlines() == [
        "modelid,segmentid",
        "NA,001",
        ",002",
        "01,003",
    ]
    loaded = ProbeKey.load(path)
    pd.testing.assert_frame_equal(probes.df, loaded.df)
    pd.testing.assert_frame_equal(
        probes.df, ProbeKey.cat([loaded.split(1, 2), loaded.split(2, 2)]).df
    )
    unknown = loaded.filter(lambda df: df["modelid"].isna())
    assert unknown.df.index.tolist() == ["002"]
    assert unknown.df["modelid"].isna().all()


@pytest.mark.parametrize(
    "segment_ids,match",
    [
        (["001", "001"], "Duplicate ProbeKey segment IDs"),
        (["001", ""], "segment IDs must be nonempty"),
        (["001", None], "segment IDs must be nonempty"),
    ],
)
def test_probe_key_requires_unique_segment_ids(segment_ids: list, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        ProbeKey(pd.DataFrame({"segmentid": segment_ids, "modelid": ["m", None]}))


def test_hyper_dataset_probes_round_trip_and_lazy_registration(
    tmp_path: Path, probes: ProbeKey
) -> None:
    segments = SegmentSet(pd.DataFrame({"id": ["001", "002", "003", "enroll"]}))
    gallery = EnrollmentMap(
        pd.DataFrame({"modelid": ["NA", "01"], "segmentid": ["enroll", "enroll"]})
    )
    dataset = HyperDataset(
        segments,
        enrollments={"gallery_ossi_example": gallery},
        probes={"probes_ossi_example": probes},
    )
    source = tmp_path / "source"
    dataset.save(source)
    path = source / "probes_ossi_example.csv"
    manifest = yaml.safe_load((source / "dataset.yaml").read_text())
    assert manifest["probes"] == {"probes_ossi_example": path.name}

    lazy = HyperDataset.load(source)
    assert list(lazy.probes_keys()) == ["probes_ossi_example"]
    assert path in lazy.get_dataset_files()
    assert lazy._probes["probes_ossi_example"] is None
    pd.testing.assert_frame_equal(
        probes.df, lazy.probes_value("probes_ossi_example", keep_loaded=False).df
    )
    assert lazy._probes["probes_ossi_example"] is None

    eager = HyperDataset.load(source, lazy=False)
    assert isinstance(eager._probes["probes_ossi_example"], ProbeKey)
    pd.testing.assert_frame_equal(
        probes.df, eager.probes_value("probes_ossi_example").df
    )
    destination = tmp_path / "tsv"
    lazy.save(destination, table_sep="\t", force_save_all=True)
    reloaded = HyperDataset.load(destination, lazy=False)
    pd.testing.assert_frame_equal(
        probes.df, reloaded.probes_value("probes_ossi_example").df
    )
    assert (destination / "probes_ossi_example.tsv").is_file()


def test_hyper_dataset_filters_and_removes_probe_keys(
    tmp_path: Path, probes: ProbeKey
) -> None:
    path = tmp_path / "reference.csv"
    probes.save(path)
    dataset = HyperDataset(SegmentSet(pd.DataFrame({"id": ["001", "002", "003"]})))
    dataset.add_probes("probe_key", path)
    output = tmp_path / "dataset"
    dataset.save(output)
    dataset = HyperDataset.load(output)
    dataset.filter_by_segments(["001", "002"])
    assert dataset.probes_value("probe_key").df.index.tolist() == ["001", "002"]
    assert dataset.probes_value("probe_key").df.loc["001", "modelid"] == "NA"
    assert pd.isna(dataset.probes_value("probe_key").df.loc["002", "modelid"])
    dataset.save(output)
    dataset = HyperDataset.load(output)
    assert len(dict(dataset.probes())["probe_key"]) == 2
    dataset.remove_probes()
    dataset.save(output)
    assert list(HyperDataset.load(output).probes_keys()) == []
    assert not (output / "probe_key.csv").exists()
    assert path.is_file()


def test_hyper_dataset_rejects_probe_path_collisions(
    tmp_path: Path, probes: ProbeKey
) -> None:
    dataset = HyperDataset(
        SegmentSet(pd.DataFrame({"id": ["001", "002", "003"]})),
        probes={"segments": probes},
    )
    for force in (False, True):
        with pytest.raises(ValueError, match="Probe manifest names conflict"):
            dataset.save(tmp_path, force_save_all=force)
        assert not (tmp_path / "segments.csv").exists()
