"""Checks for the preprocessing variants, on made-up images (no download, no segmentation model).

Run: uv run python tests/test_preprocess.py (pytest also collects the test_ functions).
"""

import tempfile
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from dig_image_project.config import load_config
from dig_image_project.data.preprocess import clahe, denoise, preprocess, sharpen

ROOT = Path(__file__).parents[1]


def test_filters_do_their_job():
    ramp = np.tile(np.linspace(100, 120, 64, dtype=np.uint8), (64, 1))
    dull = np.dstack([ramp] * 3)  # low contrast
    assert clahe(dull).std() > dull.std()

    step = np.full((64, 64, 3), 100, np.uint8)
    step[:, 32:] = 150
    assert sharpen(step).std() > step.std()  # overshoot at the edge

    noise = np.random.default_rng(0).normal(0, 10, (64, 64, 3))
    noisy = np.clip(128 + noise, 0, 255).astype(np.uint8)
    assert denoise(noisy).std() < noisy.std()

    for f in (clahe, sharpen, denoise):
        assert f(noisy).shape == noisy.shape and f(noisy).dtype == np.uint8


def test_variant_gets_its_own_images_metadata_and_cache():
    with tempfile.TemporaryDirectory() as tmp:
        data = Path(tmp) / "data"
        files = ["images/TH/a.jpg", "images/NA/b.jpg"]
        gray = cv2.imencode(".jpg", np.full((32, 32, 3), 128, np.uint8))[1]
        for f in files:
            (data / f).parent.mkdir(parents=True)
            gray.tofile(data / f)
        pd.DataFrame(
            {
                "file_name": files,
                "country_code": ["TH", "NA"],
                "country_name": ["Thailand", "Namibia"],
                "label": [1, 0],
                "sequence": ["s1", "s2"],
                "split": ["train", "test"],
            }
        ).to_csv(data / "metadata.csv", index=False)
        cfg = replace(
            load_config(ROOT / "config.yaml"),
            data_dir=str(data),
            output_dir=f"{tmp}/out",
            cache_dir=f"{tmp}/out/feature_cache",
        )

        variant = load_config(preprocess(cfg, "sharpen"))
        assert variant.data_dir == f"{data}_sharpen"
        assert variant.cache_dir == f"{tmp}/out_sharpen/feature_cache"
        assert all((Path(variant.data_dir) / f).exists() for f in files)
        metadata = (Path(variant.data_dir) / "metadata.csv").read_text()
        assert metadata == (data / "metadata.csv").read_text()
        assert replace(variant, data_dir="", output_dir="", cache_dir="") == replace(
            cfg, data_dir="", output_dir="", cache_dir=""
        )


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
