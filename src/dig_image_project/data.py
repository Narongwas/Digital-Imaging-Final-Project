"""Dataset loading. The data folder, written by `prepare-data` (osv5m.py), holds metadata.csv
(file_name, country_code, country_name, label, sequence, split) and images/<COUNTRY_CODE>/.
"""

from pathlib import Path

import pandas as pd

COLUMNS = {"file_name", "country_code", "country_name", "label", "sequence", "split"}


def load_metadata(data_dir: str) -> pd.DataFrame:
    root = Path(data_dir)
    # keep_default_na=False: "NA" is Namibia's country code, not a missing value.
    df = pd.read_csv(
        root / "metadata.csv",
        keep_default_na=False,
        dtype={"country_code": str, "sequence": str},
    )
    missing = COLUMNS - set(df.columns)
    if missing:
        raise ValueError(
            f"metadata.csv is missing columns: {sorted(missing)}. Run prepare-data."
        )
    df["image_path"] = [str(root / f) for f in df["file_name"]]
    absent = [p for p in df["image_path"] if not Path(p).exists()]
    if absent:
        raise FileNotFoundError(
            f"{len(absent)} images listed in metadata.csv are missing, e.g. {absent[0]}. "
            "Run prepare-data again."
        )
    return df


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (train, val, test) from the split column. Rows keep the index of df."""
    return tuple(df[df["split"] == name] for name in ("train", "val", "test"))
