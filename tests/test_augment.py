"""Checks for the train-image augmentations and their feature cache, without CLIP.

Run: uv run python tests/test_augment.py (pytest also collects the test_ functions).
"""

import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import yaml
from PIL import Image

from dig_image_project.config import AUGMENTS, load_config
from dig_image_project.model import encoder

CONFIG = Path(__file__).parents[1] / "config.yaml"


def test_every_config_name_has_a_transform():
    assert set(encoder.AUGMENTATIONS) == set(AUGMENTS)
    image = Image.new("RGB", (910, 512), (90, 120, 160))
    out = encoder.augmentation(list(AUGMENTS), 336)(image)
    assert isinstance(out, Image.Image)  # the processor takes it from here


def test_config_rejects_unknown_or_missing_augment():
    settings = yaml.safe_load(CONFIG.read_text())
    for augment, views in ((["flip"], 1), ([], 1)):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.yaml"
            path.write_text(
                yaml.safe_dump({**settings, "augment": augment, "augment_views": views})
            )
            try:
                load_config(path)
            except ValueError:
                continue
            raise AssertionError(f"accepted augment={augment}, augment_views={views}")


def test_each_augmentation_gets_its_own_cache_file():
    """A changed augmentation must compute new features, not reuse the old file."""
    df = pd.DataFrame({"file_name": ["a.jpg", "b.jpg"], "image_path": ["a", "b"]})
    processor = SimpleNamespace(crop_size={"height": 336})
    calls = []

    def fake_features(model, processor, paths, *args, augment=None):
        calls.append(repr(augment))
        return np.zeros((len(paths), 4), np.float32)

    with (
        tempfile.TemporaryDirectory() as cache,
        patch.object(encoder, "image_features", fake_features),
    ):
        for augment in (["color_jitter"], ["gaussian_blur"], ["color_jitter"]):
            encoder.cached_image_features(
                None, processor, df, cache, "org/clip", 32, 0, 0, augment
            )
        files = sorted(p.name for p in Path(cache).iterdir())
    assert len(calls) == 2  # the third run reads the first one's file
    assert len(files) == 2 and all(f.startswith("org__clip__aug0_") for f in files)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
