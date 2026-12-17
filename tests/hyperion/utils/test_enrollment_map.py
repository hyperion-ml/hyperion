from pathlib import Path

import pandas as pd
import pytest

from hyperion.utils import EnrollmentMap


@pytest.mark.parametrize("extension", (".csv", ".tsv"))
@pytest.mark.parametrize("nist_compatible", (True, False))
def test_load_preserves_leading_zeros(
    tmp_path: Path, extension: str, nist_compatible: bool
) -> None:
    enrollment = EnrollmentMap(
        pd.DataFrame({"id": ["06866", "00042"], "segmentid": ["00012", "00456"]})
    )
    path = tmp_path / f"enrollment{extension}"
    enrollment.save(path, nist_compatible=nist_compatible)

    loaded = EnrollmentMap.load(path)
    assert loaded.df.index.tolist() == ["06866", "00042"]
    assert loaded["segmentid"].tolist() == ["00012", "00456"]
