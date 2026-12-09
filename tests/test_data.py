"""Checks for the OSV-5M sampling and val split, on made-up rows (no download).

Run: uv run python tests/test_data.py (pytest also collects the test_ functions).
"""

import tempfile
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from PIL import Image

from dig_image_project.config import load_config
from dig_image_project.data import dataset
from dig_image_project.data.osv5m import cap_for, country_name, sample, val_sequences
from dig_image_project.model.encoder import augment, cached
from dig_image_project.model.segmentation import class_shares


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


def test_train_inputs_are_the_clean_rows_then_each_augmented_views_own():
    df = pd.DataFrame(
        {
            "file_name": [f"{i}.jpg" for i in range(5)],
            "label": [0, 1, 0, 1, 0],
            "split": ["train", "val", "train", "test", "train"],
        }
    )

    def fake_features(model, processor, rows, *args, augment_view=None):
        """Row index and view (-1 = clean) as the columns."""
        view = -1 if augment_view is None else augment_view
        return np.stack([rows.index, np.full(len(rows), view)], 1)

    def code(rows, view):
        """10 x row index + view + 1: which image, and which view of it (0 = clean)."""
        return rows.index.to_numpy() * 10 + (0 if view is None else view + 1)

    def fake_shares(cfg, rows, view=None):
        return code(rows, view)[:, None].astype(np.float32)

    def fake_maps(cfg, rows, view=None):
        return np.broadcast_to(
            code(rows, view)[:, None, None], (len(rows), 2, 2)
        ).astype(np.uint8)

    cfg = replace(
        load_config(Path(__file__).parents[1] / "config.yaml"),
        augment_views=2,
        heads=["mlp", "mlp_seg", "mlp_seg_cnn"],
    )
    with (
        patch.object(dataset, "load_metadata", return_value=df),
        patch.object(dataset, "load_clip", return_value=(None, None)),
        patch.object(dataset, "cached_image_features", fake_features),
        patch.object(dataset, "cached_class_fractions", fake_shares),
        patch.object(dataset, "cached_class_maps", fake_maps),
    ):
        _, _, X, y, _, extra = dataset.load_features(cfg)
    assert X["train"].tolist() == [[i, v] for v in (-1, 0, 1) for i in (0, 2, 4)]
    assert y["train"].tolist() == [0, 0, 0] * 3
    assert X["val"].tolist() == [[1, -1]] and X["test"].tolist() == [[3, -1]]
    # Each seg head's rows are those of its own image and view: an augmented row's seg comes
    # from its augmented image, not the clean one.
    for head in ("mlp_seg", "mlp_seg_cnn"):
        for name in X:
            seg = extra[head][name].reshape(len(X[name]), -1)[:, 0]
            assert seg.tolist() == (X[name][:, 0] * 10 + X[name][:, 1] + 1).tolist()


def test_augmented_view_is_the_same_in_every_pass():
    image = Image.fromarray(
        np.random.default_rng(0).integers(0, 256, (4, 10, 3), dtype=np.uint8)
    )
    view0 = np.asarray(augment(image, "data/1.jpg", 0))
    state = torch.get_rng_state()
    augment(image, "data/1.jpg", 0)
    assert torch.equal(torch.get_rng_state(), state)  # the global RNG is left as it was
    torch.manual_seed(123)  # and plays no part: the same view, whatever its state
    assert (np.asarray(augment(image, "data/1.jpg", 0)) == view0).all()
    assert (np.asarray(augment(image, "data/1.jpg", 1)) != view0).any()


def test_class_shares_count_the_whole_image():
    # One 6 x 2 image of classes 0..2 (class 3 absent): 4 pixels of 0, 2 of 1 and 6 of 2.
    labels = torch.tensor([[[0, 0], [0, 0], [1, 2], [1, 2], [2, 2], [2, 2]]])
    assert torch.allclose(class_shares(labels, 4), torch.tensor([[4, 2, 6, 0]]) / 12)


def test_cache_rows_follow_the_file_names_not_the_cache_order(tmp_path=None):
    path = Path(tmp_path or tempfile.mkdtemp()) / "c.npz"
    df = pd.DataFrame({"file_name": ["a.jpg", "b.jpg", "c.jpg"]})
    cached(path, df, lambda: np.array([[1.0], [2.0], [3.0]]))
    # A smaller set in another order is read from the cache, each row still with its own file.
    rows = cached(path, df.iloc[[2, 0]], lambda: None)
    assert rows.tolist() == [[3.0], [1.0]]


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
