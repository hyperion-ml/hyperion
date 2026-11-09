"""Completion marker lifecycle for dataset preparation."""

from pathlib import Path

import pytest

from hyperion.data_prep import DataPrep


@pytest.fixture
def preparer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> DataPrep:
    """Create a registered preparer without changing the shared registry.

    Args:
        tmp_path: Temporary corpus and output root.
        monkeypatch: Fixture restoring the registry after each test.

    Returns:
        A preparer that records calls and can simulate a failed save.
    """
    monkeypatch.setattr(DataPrep, "registry", DataPrep.registry.copy())

    class TestPrep(DataPrep):
        """Minimal preparer for testing the inherited public method.

        Attributes:
            corpus_dir: Input corpus root inherited from DataPrep.
            output_dir: Output root inherited from DataPrep.
            use_kaldi_ids: Inherited identifier formatting flag.
            target_sample_freq: Inherited resampling setting.
            num_threads: Inherited worker count.
            calls: Number of preparation attempts.
            fail: Whether to simulate a save failure.
        """

        calls = 0
        fail = False

        @staticmethod
        def dataset_name() -> str:
            """Return the test registry key."""
            return "test_completion_marker"

        def _prepare(self) -> None:
            """Simulate output saving with an optional failure."""
            assert not (self.output_dir / ".done").exists()
            self.calls += 1
            (self.output_dir / "manifest").write_text(str(self.calls))
            if self.fail:
                raise RuntimeError("save failed")

    return TestPrep(tmp_path, tmp_path / "output")


def test_prepare_marks_success_and_runs_again(preparer: DataPrep) -> None:
    """Successful direct calls mark completion and never skip a requested rerun.

    Args:
        preparer: Temporary dataset preparer.
    """
    preparer.prepare()
    assert (preparer.output_dir / ".done").is_file()
    preparer.prepare()
    assert (preparer.output_dir / ".done").is_file()
    assert (preparer.output_dir / "manifest").read_text() == "2"


@pytest.mark.parametrize("previously_completed", [False, True])
def test_failed_prepare_leaves_no_marker(
    preparer: DataPrep, previously_completed: bool
) -> None:
    """Failures leave no completion marker, including after an earlier success.

    Args:
        preparer: Temporary dataset preparer.
        previously_completed: Whether a previous successful output exists.
    """
    if previously_completed:
        preparer.prepare()
    preparer.fail = True
    with pytest.raises(RuntimeError, match="save failed"):
        preparer.prepare()
    assert not (preparer.output_dir / ".done").exists()
    preparer.fail = False
    preparer.prepare()
    assert (preparer.output_dir / ".done").is_file()


def test_registered_preparers_inherit_completion_lifecycle() -> None:
    """Every registered corpus uses the shared public preparation method."""
    for cls in DataPrep.registry.values():
        assert cls.prepare is DataPrep.prepare
        assert cls._prepare is not DataPrep._prepare
