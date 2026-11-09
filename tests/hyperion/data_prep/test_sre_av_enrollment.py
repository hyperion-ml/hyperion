from pathlib import Path

import pytest

from hyperion.data_prep.sre21 import SRE21DataPrep
from hyperion.data_prep.sre24 import SRE24DataPrep


@pytest.mark.parametrize(
    "prep_class,subset",
    [(SRE21DataPrep, "dev"), (SRE24DataPrep, "dev")],
)
def test_sre_av_prep_rejects_combined_enrollment(
    tmp_path: Path, prep_class, subset: str
) -> None:
    with pytest.raises(ValueError, match="no combined audio-visual enrollment"):
        prep_class(
            corpus_dir=tmp_path / "corpus",
            modality="audio-visual",
            subset=subset,
            partition="enrollment",
            output_dir=tmp_path / "out",
        )
