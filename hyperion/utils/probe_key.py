"""Probe ground truth for open-set speaker identification."""

from pathlib import Path
from typing import Optional, Union

import pandas as pd

from .info_table import InfoTable
from .misc import PathLike


class ProbeKey(InfoTable):
    """Store one ground-truth model ID per probe segment.

    A missing model ID denotes a probe from a speaker outside the gallery.
    In memory, the segment ID is stored as the ``id`` column and index.
    CSV and TSV files store ``modelid`` and ``segmentid``, with a blank model
    ID for unknown probes.

    Attributes:
        df (pd.DataFrame): Probe IDs and their nullable model IDs.
    """

    def __init__(self, df: Union[pd.DataFrame, "ProbeKey"]) -> None:
        """Validate and normalize a probe table.

        Args:
            df: Table with a unique segment ID and a nullable model ID per row.
        """
        if isinstance(df, ProbeKey):
            df = df.df
        id_col = "segmentid" if "segmentid" in df else "id"
        if id_col not in df or "modelid" not in df:
            raise ValueError("ProbeKey requires segmentid (or id) and modelid columns")
        if id_col == "segmentid" and "id" in df:
            raise ValueError("ProbeKey accepts either segmentid or id, not both")

        df = df[[id_col, "modelid"]].rename(columns={id_col: "id"})
        df["id"] = df["id"].astype("string")
        if df["id"].isna().any() or df["id"].str.strip().eq("").any():
            raise ValueError("ProbeKey segment IDs must be nonempty")
        duplicates = df["id"].duplicated()
        if duplicates.any():
            ids = df.loc[duplicates, "id"].head().tolist()
            raise ValueError(f"Duplicate ProbeKey segment IDs: {ids}")
        models = df["modelid"].astype("string")
        df["modelid"] = models.mask(models.str.strip().eq(""))
        df.set_index("id", drop=False, inplace=True)
        super().__init__(df)

    @staticmethod
    def is_valid_df(df: pd.DataFrame) -> bool:
        """Check whether a DataFrame slice contains both probe columns.

        Args:
            df: Candidate table.

        Returns:
            Whether the required in-memory columns are present.
        """
        return "id" in df and "modelid" in df

    @classmethod
    def load(cls, file_path: PathLike, sep: Optional[str] = None) -> "ProbeKey":
        """Read probe labels while preserving literal IDs such as ``NA``.

        Args:
            file_path: CSV or TSV path.
            sep: Column separator, inferred from the extension by default.

        Returns:
            The probe table.
        """
        path = Path(file_path)
        delimiter = sep if sep is not None else ("\t" if path.suffix == ".tsv" else ",")
        try:
            df = pd.read_csv(path, sep=delimiter, dtype="string", keep_default_na=False)
            if not isinstance(df.index, pd.RangeIndex):
                raise ValueError("Rows contain more fields than the column header")
            return cls(df)
        except ValueError as error:
            raise ValueError(f"Invalid ProbeKey table {path}: {error}") from error

    def save(self, file_path: PathLike, sep: Optional[str] = None) -> None:
        """Write probe ground truth with blank model IDs for unknown probes.

        Args:
            file_path: CSV or TSV path.
            sep: Column separator, inferred from the extension by default.
        """
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        delimiter = sep if sep is not None else ("\t" if path.suffix == ".tsv" else ",")
        self.df.rename(columns={"id": "segmentid"}).to_csv(
            path, columns=["modelid", "segmentid"], sep=delimiter, index=False
        )
