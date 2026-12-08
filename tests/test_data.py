"""Checks for the OSV-5M sampling and val split, on made-up rows (no download).

Run: uv run python tests/test_data.py (pytest also collects the test_ functions).
"""

from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from dig_image_project.config import load_config
from dig_image_project.data import dataset
from dig_image_project.data.osv5m import cap_for, country_name, sample, val_sequences


def rows(counts: dict[str, int], per_sequence: int) -> pd.DataFrame:
    """counts[country] images, in sequences of per_sequence frames."""
    return pd.DataFrame(
        [
            {"id": f"{c}{i}", "country": c, "sequence": f"{c}-{i // per_sequence}"}
            for c, n in counts.items()
            for i in range(n)
        ]
    )


def test_cap_fills_total_and_keeps_small_countries():
    counts = pd.Series({"SG": 5, "TH": 100, "US": 1000})
    assert cap_for(counts, 300) == 195  # 5 + 100 + 195
    assert cap_for(counts, 10_000) == 1000  # enough for everything

    df = rows({"SG": 5, "TH": 100, "US": 1000}, per_sequence=10)
    small, large = sample(df, 300, seed=0), sample(df, 600, seed=0)
    assert len(small) == 300
    assert small["country"].value_counts().to_dict() == {"US": 195, "TH": 100, "SG": 5}
    assert set(small["id"]) <= set(large["id"])  # raising num_images only adds images


def test_val_takes_whole_sequences_and_leaves_train_in_every_country():
    df = rows({"AD": 3, "TH": 200, "US": 400}, per_sequence=4)
    df.loc[df["id"] == "TH0", "sequence"] = "US-0"  # a sequence crossing a border
    val = val_sequences(df, share=0.125, seed=0)
    is_val = df["sequence"].isin(val)
    train_seqs = set(df.loc[~is_val, "sequence"])
    assert not train_seqs & val
    assert "US-0" not in val
    assert set(df.loc[~is_val, "country"]) == {"AD", "TH", "US"}
    for country, n in df["country"].value_counts().items():
        assert is_val[df["country"] == country].sum() <= 0.125 * n


def test_country_names():
    assert country_name("KR") == "South Korea"
    assert country_name("XK") == "Kosovo"


def test_train_features_are_the_clean_rows_then_each_augmented_view():
    df = pd.DataFrame(
        {
            "file_name": [f"{i}.jpg" for i in range(5)],
            "label": [0, 1, 0, 1, 0],
            "split": ["train", "val", "train", "test", "train"],
        }
    )

    def fake_features(model, processor, rows, *args, augment_view=None, augment=()):
        """Row index and view (-1 = clean) as the two feature columns."""
        view = -1 if augment_view is None else augment_view
        return np.stack([rows.index, np.full(len(rows), view)], 1).astype(np.float32)

    cfg = replace(
        load_config(Path(__file__).parents[1] / "config.yaml"), augment_views=2
    )
    with (
        patch.object(dataset, "load_metadata", return_value=df),
        patch.object(dataset, "load_clip", return_value=(None, None)),
        patch.object(dataset, "cached_image_features", fake_features),
    ):
        _, _, X, y, _ = dataset.load_features(cfg)
    assert X["train"].tolist() == [[i, v] for v in (-1, 0, 1) for i in (0, 2, 4)]
    assert y["train"].tolist() == [0, 0, 0] * 3
    assert X["val"].tolist() == [[1, -1]] and X["test"].tolist() == [[3, -1]]


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
