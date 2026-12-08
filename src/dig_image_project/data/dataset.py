"""Dataset loading, shared by train and evaluate: metadata.csv, its split and the CLIP features
per split. The data folder, written by `prepare-data` (data/osv5m.py), holds metadata.csv
(file_name, country_code, country_name, label, sequence, split) and images/<COUNTRY_CODE>/.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from dig_image_project.config import Config
from dig_image_project.model.encoder import DEVICE, cached_image_features, load_clip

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


def load_features(cfg: Config):
    """Return (countries, splits, X, y, CLIP model): metadata, split and CLIP features per split.
    X["train"] also holds augment_views augmented copies of the train images after the clean ones."""
    df = load_metadata(cfg.data_dir)
    countries = df.drop_duplicates("label").sort_values("label")
    if countries["label"].tolist() != list(range(len(countries))):
        raise ValueError(
            "metadata.csv labels must be 0..K-1 with one country per label"
        )
    parts = dict(zip(("train", "val", "test"), split(df)))
    print("Device:", DEVICE)
    for name, part in parts.items():
        if part.empty:
            raise ValueError(
                f"The {name} split is empty: raise num_images and run prepare-data again"
            )
        print(f"{name}: {len(part)} images")

    model, processor = load_clip(cfg.clip_model)

    def features(rows: pd.DataFrame, view: int | None = None) -> np.ndarray:
        return cached_image_features(
            model,
            processor,
            rows,
            cfg.cache_dir,
            cfg.clip_model,
            cfg.batch_size,
            cfg.num_workers,
            augment_view=view,
            augment=cfg.augment,
        )

    train = parts["train"]
    # Missing augmented views first, each dropped once cached, so CLIP runs before the large
    # arrays below are in RAM (with them, a 14 GB machine ran out of memory).
    for view in range(cfg.augment_views):
        features(train, view)
    clean = features(df)
    X = {name: clean[part.index.to_numpy()] for name, part in parts.items()}
    del clean
    # np.resize repeats the clean rows to the full size; each view then overwrites its block in
    # place (np.concatenate would hold every view twice).
    n = len(train)
    X["train"] = np.resize(
        X["train"], ((cfg.augment_views + 1) * n, X["train"].shape[1])
    )
    for view in range(cfg.augment_views):
        X["train"][(view + 1) * n : (view + 2) * n] = features(train, view)
    y = {name: part["label"].to_numpy() for name, part in parts.items()}
    y["train"] = np.tile(y["train"], cfg.augment_views + 1)
    return countries, parts, X, y, model
