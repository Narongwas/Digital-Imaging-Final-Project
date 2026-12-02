import hashlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dig_image_project.config import load_config
from dig_image_project.data import infer_source_type, split
from dig_image_project.probes import MLPClassifier, fit_mlp

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "config.yaml")


def test_source_sequence_split_keeps_sequences_apart():
    names = [
        f"images/{cc}/{cc}_{src}_{i:04d}.jpg"
        for cc in ("TH", "VN")
        for src in ("geoguessr", "street_view")
        for i in range(100)
    ]
    df = pd.DataFrame(
        {"file_name": names, "country_code": [n.split("/")[1] for n in names]}
    )
    df["source_type"] = df["file_name"].map(infer_source_type)

    train, val, test = split(df, CFG)

    # 10 blocks of 10 frames per (country, source): 7 / 1 / 2 blocks.
    assert (len(train), len(val), len(test)) == (280, 40, 80)
    assert not set(train["split_group"]) & set(val["split_group"])
    assert not set(train["split_group"]) & set(test["split_group"])
    assert not set(val["split_group"]) & set(test["split_group"])


def test_split_matches_paper():
    """GeoSEAN's split of the Kaggle copy: 3,392 / 486 / 972 images (hashes from its test suite)."""
    metadata_path = Path(CFG.data_dir) / "metadata.csv"
    if not metadata_path.exists():
        pytest.skip(f"Kaggle copy of the dataset not found at {CFG.data_dir}")
    df = pd.read_csv(metadata_path)
    df["source_type"] = df["file_name"].map(infer_source_type)

    train, val, test = split(df, CFG)

    def sha(part):
        return hashlib.sha256("\n".join(part["file_name"]).encode()).hexdigest()

    assert (
        test["file_name"].tolist()
        == (ROOT / "tests/fixtures/paper_test_files.txt").read_text().split()
    )
    assert (
        sha(train) == "169f4d0fde69306efc2ee6b54ef215153773b7a39921f1e5cfc37ff0c4fd5add"
    )
    assert (
        sha(val) == "50b06525a45ffbba082420d79e8630a20528165b867c7c0059989d7a639a7f4d"
    )


def test_mlp_learns_and_round_trips(tmp_path):
    rng = np.random.default_rng(0)
    centers = rng.normal(size=(3, 16)) * 3
    y = np.repeat(np.arange(3), 40)
    X = (centers[y] + rng.normal(size=(len(y), 16))).astype(np.float32)
    params = {
        "hidden_dim": 32,
        "num_layers": 2,
        "dropout": 0.2,
        "activation": "silu",
        "lr": 0.001,
    }

    clf = fit_mlp(replace(CFG, mlp_max_epochs=30), params, X, y, X, y, num_classes=3)
    clf.save(tmp_path / "probe.pt", ["AA", "BB", "CC"], "some/encoder")
    loaded, class_names, encoder = MLPClassifier.load(tmp_path / "probe.pt")

    assert (clf.predict(X) == y).mean() > 0.9
    assert np.allclose(loaded.predict_proba(X), clf.predict_proba(X), atol=1e-6)
    assert (class_names, encoder) == (["AA", "BB", "CC"], "some/encoder")
