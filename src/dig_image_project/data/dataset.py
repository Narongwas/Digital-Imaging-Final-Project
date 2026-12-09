"""Dataset loading, shared by train and evaluate: metadata.csv, its split and the CLIP features
per split. The data folder, written by `prepare-data` (data/osv5m.py), holds metadata.csv
(file_name, country_code, country_name, label, sequence, split) and images/<COUNTRY_CODE>/.
"""

from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from dig_image_project.config import Config
from dig_image_project.model.encoder import (
    DEVICE,
    cached_image_features,
    load_clip,
)
from dig_image_project.model.segmentation import (
    cached_class_fractions,
    cached_class_maps,
)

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
    """Return (countries, splits, X, y, CLIP model, extra): metadata, split and CLIP features per
    split (center crop, float16). X["train"] also holds augment_views augmented views of the
    train images after the clean ones. extra: per head in heads that takes more than X, its input
    per split, rows matching X's, each augmented row's from its own augmented image: the class
    shares of mlp_seg and the class maps of mlp_seg_cnn (beside X); empty without one."""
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

    def clip(rows, view):
        return cached_image_features(
            model,
            processor,
            rows,
            cfg.cache_dir,
            cfg.clip_model,
            cfg.batch_size,
            cfg.num_workers,
            augment_view=view,
        )

    # Every cached input the heads need: (rows, view) -> its rows, view None = the clean images.
    sources = {"clip": clip}
    if "mlp_seg" in cfg.heads:
        sources["mlp_seg"] = partial(cached_class_fractions, cfg)
    if "mlp_seg_cnn" in cfg.heads:
        sources["mlp_seg_cnn"] = partial(cached_class_maps, cfg)
    train = parts["train"]
    # Missing caches first, each dropped once made, so CLIP and SegFormer run before the large
    # arrays below are in RAM (with them, a 14 GB machine ran out of memory).
    for get in sources.values():
        get(df, view=None)
        for view in range(cfg.augment_views):
            get(train, view=view)

    def stacked(get) -> dict[str, np.ndarray]:
        """get's rows per split: the clean images', then in train each augmented view's."""
        clean = get(df, view=None)
        out = {name: clean[part.index.to_numpy()] for name, part in parts.items()}
        del clean
        # np.resize repeats the clean rows to the full size; each view then overwrites its block
        # in place (np.concatenate would hold every view twice).
        n = len(train)
        out["train"] = np.resize(
            out["train"], ((cfg.augment_views + 1) * n, *out["train"].shape[1:])
        )
        for view in range(cfg.augment_views):
            out["train"][(view + 1) * n : (view + 2) * n] = get(train, view=view)
        return out

    # float16: an older cache may be float32, and RAM is tight.
    X = stacked(lambda rows, view: clip(rows, view).astype(np.float16))
    extra = {}
    for head in ("mlp_seg", "mlp_seg_cnn"):
        if head in sources:
            extra[head] = stacked(sources[head])
    y = {name: part["label"].to_numpy() for name, part in parts.items()}
    y["train"] = np.tile(y["train"], cfg.augment_views + 1)
    return countries, parts, X, y, model, extra
