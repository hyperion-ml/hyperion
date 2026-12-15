"""Output-contract checks shared by spoofing dataset preparation tests."""

import pytest

from hyperion.utils import HyperDataset

_SPOOF_DATASETS = {
    "add2022",
    "add2023",
    "asvspoof2015",
    "asvspoof2017",
    "asvspoof2019",
    "asvspoof2021",
    "asvspoof2024",
    "codec_fake_wu",
    "codec_fake_xie",
    "codec_fake_plus",
    "dfadd",
    "fake_or_real",
    "in_the_wild",
    "librisevoc",
    "sonar",
    "spoofceleb",
    "mlaad",
    "mailabs",
    "voice_privacy_attacker_challenge",
}


@pytest.fixture(autouse=True)
def check_component_usage_on_save(monkeypatch):
    """Check the saved output contract for all real preparation test fixtures."""
    original_save = HyperDataset.save

    def checked_save(dataset, *args, **kwargs):
        segments = dataset.segments().df
        if "dataset" in segments and set(segments.dataset.dropna()) & _SPOOF_DATASETS:
            for column, model_column, resynth_column in (
                ("vocoder_used", "vocoder", "vocoder_resynth"),
                ("neural_codec_used", "neural_codec_type", "neural_codec_resynth"),
            ):
                assert column in segments
                assert set(segments[column].dropna()) <= {"Y", "N"}
                if resynth_column in segments:
                    assert (
                        segments.loc[segments[resynth_column].eq("Y"), column]
                        .eq("Y")
                        .fillna(False)
                        .all()
                    )
                if model_column in segments:
                    known = segments[model_column].notna() & ~segments[
                        model_column
                    ].isin(["", "unknown", "unknown_codec"])
                    assert segments.loc[known, column].eq("Y").fillna(False).all()
                labels = set(segments[column].dropna())
                if labels:
                    assert labels == set(dataset.classes_value(column).df.index)
                else:
                    assert column not in dataset.classes_keys()
        return original_save(dataset, *args, **kwargs)

    monkeypatch.setattr(HyperDataset, "save", checked_save)
