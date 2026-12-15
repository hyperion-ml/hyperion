"""Diagnostics for malformed metadata tables."""

from pathlib import Path

import pandas as pd
import pytest

from hyperion.utils import ClassInfo, InfoTable


@pytest.mark.parametrize(
    "table_type,filename,contents",
    [
        (ClassInfo, "classes.csv", "id\none\ntwo,three,four\n"),
        (InfoTable, "segments.scp", "one speaker\ntwo speaker extra\n"),
    ],
)
def test_parser_error_includes_filename_and_original_error(
    tmp_path: Path, table_type: type, filename: str, contents: str
) -> None:
    path = tmp_path / filename
    path.write_text(contents)

    with pytest.raises(pd.errors.ParserError) as exc_info:
        table_type.load(path)

    assert str(path) in str(exc_info.value)
    assert "Error tokenizing data" in str(exc_info.value)
    assert isinstance(exc_info.value.__cause__, pd.errors.ParserError)


def test_empty_class_table_error_includes_filename(tmp_path: Path) -> None:
    path = tmp_path / "empty_classes.csv"
    path.write_text("")

    with pytest.raises(pd.errors.EmptyDataError) as exc_info:
        ClassInfo.load(path)

    assert str(path) in str(exc_info.value)
    assert "No columns to parse from file" in str(exc_info.value)
    assert isinstance(exc_info.value.__cause__, pd.errors.EmptyDataError)
