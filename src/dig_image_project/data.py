"""Dataset loading and the 70/10/20 train/val/test split.

The data folder holds metadata.csv (file_name, country_code, country_name, label) and
images/<COUNTRY_CODE>/.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from dig_image_project.config import Config


def load_metadata(data_dir: str) -> pd.DataFrame:
    root = Path(data_dir)
    df = pd.read_csv(root / "metadata.csv")
    missing = {"file_name", "country_code", "country_name", "label"} - set(df.columns)
    if missing:
        raise ValueError(f"metadata.csv is missing columns: {sorted(missing)}")
    df["image_path"] = [str(root / f) for f in df["file_name"]]
    absent = [p for p in df["image_path"] if not Path(p).exists()]
    if absent:
        raise FileNotFoundError(
            f"{len(absent)} images listed in metadata.csv are missing, e.g. {absent[0]}"
        )
    df["source_type"] = df["file_name"].map(infer_source_type)
    return df


def infer_source_type(file_name: str) -> str:
    name = Path(file_name).name.lower()
    if "street_view" in name or "streetview" in name:
        return "street_view"
    if "google" in name:
        return "google_image"
    if "geoguessr" in name:
        return "geoguessr"
    return "unknown"


def split(
    df: pd.DataFrame, cfg: Config
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (train, val, test). Rows keep the index of df."""
    if cfg.split_strategy == "stratified":
        train, rest = train_test_split(
            df, train_size=cfg.train_size, random_state=cfg.seed, stratify=df["label"]
        )
        val_share = cfg.val_size / (1 - cfg.train_size)
        val, test = train_test_split(
            rest, train_size=val_share, random_state=cfg.seed, stratify=rest["label"]
        )
        return train, val, test
    if cfg.split_strategy != "source_sequence_aware":
        raise ValueError(f"Unknown split_strategy: {cfg.split_strategy}")
    if df["source_type"].eq("unknown").all():
        raise ValueError(
            "No source type in the file names, so the source-aware split cannot run. Use the "
            "Kaggle copy (danzarchive/asean-geolocation) or set split_strategy: stratified."
        )

    # Same steps and RNG use as the GeoSEAN code, so the Kaggle copy gives the paper split.
    sequence = df["file_name"].map(lambda f: Path(f).stem.rsplit("_", 1)[-1])
    block = sequence.map(
        lambda s: int(s) // cfg.sequence_group_size if s.isdigit() else -1
    )
    df = df.assign(
        split_group=df["country_code"].astype(str)
        + "|"
        + df["source_type"]
        + "|"
        + block.astype(str)
    )
    rng = np.random.default_rng(cfg.seed)
    parts = ([], [], [])
    for _, source_df in df.groupby(["country_code", "source_type"], sort=False):
        groups = source_df["split_group"].drop_duplicates().to_numpy()
        rng.shuffle(groups)
        n = len(groups)
        n_train = max(1, round(n * cfg.train_size))
        n_val = max(1, round(n * cfg.val_size)) if n >= 3 else 0
        if n_train + n_val >= n > 1:
            n_train, n_val = max(1, n - 2), 1
        for part, chosen in zip(parts, np.split(groups, [n_train, n_train + n_val])):
            part.append(source_df[source_df["split_group"].isin(chosen)])
    return tuple(pd.concat(p) for p in parts)
