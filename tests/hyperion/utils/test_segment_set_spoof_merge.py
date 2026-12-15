"""Spoof labels when combining segment tables."""

import pandas as pd
import pytest

from hyperion.utils import ClassInfo, HyperDataset, SegmentSet


def test_cat_defaults_only_tables_without_spoof_labels() -> None:
    labeled = SegmentSet(
        pd.DataFrame({"id": ["attack", "unknown"], "spoof_det": ["spoof", None]})
    )
    unlabeled = SegmentSet(pd.DataFrame({"id": ["natural"]}))

    merged = SegmentSet.cat([labeled, unlabeled])

    assert merged.df.loc["natural", "spoof_det"] == "bonafide"
    assert merged.df.loc["attack", "spoof_det"] == "spoof"
    assert pd.isna(merged.df.loc["unknown", "spoof_det"])
    assert "spoof_det" not in unlabeled.df
    assert "spoof_det" not in SegmentSet.cat([unlabeled]).df


def test_merge_adds_default_to_spoof_class_info(tmp_path) -> None:
    attack = HyperDataset(
        SegmentSet(pd.DataFrame({"id": ["attack"], "spoof_det": ["spoof"]})),
        classes={"spoof_det": ClassInfo(pd.DataFrame({"id": ["spoof"]}))},
    )
    natural = HyperDataset(SegmentSet(pd.DataFrame({"id": ["natural"]})))
    merged = HyperDataset.merge([attack, natural])
    merged.save(tmp_path / "merged")
    loaded = HyperDataset.load(tmp_path / "merged", lazy=False)

    assert loaded.segments().df.loc["natural", "spoof_det"] == "bonafide"
    assert set(loaded.classes_value("spoof_det").df.index) == {"bonafide", "spoof"}


def test_cat_still_rejects_duplicate_ids() -> None:
    labeled = SegmentSet(pd.DataFrame({"id": ["same"], "spoof_det": ["spoof"]}))
    unlabeled = SegmentSet(pd.DataFrame({"id": ["same"]}))
    with pytest.raises(AssertionError, match="duplicated ids"):
        SegmentSet.cat([labeled, unlabeled])


def test_original_spoof_label_fallback_and_class_info(tmp_path) -> None:
    original = HyperDataset(
        SegmentSet(
            pd.DataFrame(
                {
                    "id": ["resynth"],
                    "spoof_det": ["bonafide"],
                    "original_spoof_det": ["spoof"],
                }
            )
        ),
        classes={"original_spoof_det": ClassInfo(pd.DataFrame({"id": ["spoof"]}))},
    )
    labeled = HyperDataset(
        SegmentSet(
            pd.DataFrame({"id": ["attack", "unknown"], "spoof_det": ["spoof", None]})
        )
    )
    natural = HyperDataset(SegmentSet(pd.DataFrame({"id": ["natural"]})))
    merged = HyperDataset.merge([original, labeled, natural])
    merged.save(tmp_path / "merged")
    loaded = HyperDataset.load(tmp_path / "merged", lazy=False)
    rows = loaded.segments().df
    assert rows.loc["resynth", "original_spoof_det"] == "spoof"
    assert rows.loc["attack", "original_spoof_det"] == "spoof"
    assert rows.loc["natural", "original_spoof_det"] == "bonafide"
    assert pd.isna(rows.loc["unknown", "original_spoof_det"])
    assert set(loaded.classes_value("original_spoof_det").df.index) == {
        "spoof",
        "bonafide",
    }
    assert "original_spoof_det" not in labeled.segments().df
