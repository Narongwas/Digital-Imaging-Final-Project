"""Frozen semantic segmentation (SegFormer on ADE20K, 150 classes): each image's share of pixels
per class, added to its CLIP features for the mlp_seg head, and its map of classes,
MAP_SIZE x MAP_SIZE, for the CNN branch of the mlp_seg_cnn head. An augmented view is segmented after `augment`, from the same
augmented image CLIP sees, so its seg inputs describe that image."""

from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

from dig_image_project.config import Config
from dig_image_project.model.encoder import DEVICE, _load_batch, cached, view_suffix

MAP_SIZE = 64  # side of mlp_seg_cnn's class maps: 2 GB cached for 500k images (128 would be 8 GB)


def class_shares(labels: torch.Tensor, k: int) -> torch.Tensor:
    """(images, k) float32: the share of each of k classes among the pixels of labels
    (images, height, width); each row sums to 1."""
    counts = torch.stack(
        [torch.bincount(row, minlength=k) for row in labels.flatten(1)]
    )
    return counts.float() / counts.sum(-1, keepdim=True)


@torch.no_grad()
def _segment(
    name: str, paths: list[str], batch_size, num_workers, per_batch, view=None
) -> np.ndarray:
    """per_batch(logits) of each batch of images (augmented view `view`, None = clean),
    concatenated. The logits (images, classes, 128, 128) are 1/4 of SegFormer's 512 x 512 input."""
    model = SegformerForSemanticSegmentation.from_pretrained(name).eval().to(DEVICE)
    loader = DataLoader(
        paths,
        batch_size=batch_size,
        num_workers=num_workers,
        collate_fn=partial(
            _load_batch, AutoImageProcessor.from_pretrained(name), view=view
        ),
    )
    out = []
    with torch.autocast(DEVICE, dtype=torch.float16, enabled=DEVICE == "cuda"):
        for x in tqdm(loader, desc=f"Segmentation{view_suffix(view)}"):
            out.append(per_batch(model(pixel_values=x.to(DEVICE)).logits).cpu().numpy())
    return np.concatenate(out)


def class_fractions(
    name: str, paths: list[str], batch_size=32, num_workers=0, view=None
) -> np.ndarray:
    """(images, classes) float32: class_shares of each image."""
    return _segment(
        name,
        paths,
        batch_size,
        num_workers,
        lambda logits: class_shares(logits.argmax(1), logits.shape[1]),
        view,
    )


def class_maps(
    name: str, paths: list[str], batch_size=32, num_workers=0, size=MAP_SIZE, view=None
) -> np.ndarray:
    """(images, size, size) uint8: the class of each pixel, from the logits average-pooled to
    size x size (so a pixel takes the class most likely over its whole area)."""
    return _segment(
        name,
        paths,
        batch_size,
        num_workers,
        lambda logits: (
            F.adaptive_avg_pool2d(logits.float(), size).argmax(1).to(torch.uint8)
        ),
        view,
    )


def cached_class_fractions(
    cfg: Config, df: pd.DataFrame, view: int | None = None
) -> np.ndarray:
    """class_fractions of every row of df's image (augmented view `view`, None = clean), in order,
    cached like the CLIP features."""
    name = cfg.seg_model.replace("/", "__") + view_suffix(view)
    return cached(
        Path(cfg.cache_dir) / f"{name}.npz",
        df,
        lambda: class_fractions(
            cfg.seg_model,
            df["image_path"].tolist(),
            cfg.batch_size,
            cfg.num_workers,
            view,
        ),
    )


def cached_class_maps(
    cfg: Config, df: pd.DataFrame, view: int | None = None
) -> np.ndarray:
    """class_maps of every row of df's image (augmented view `view`, None = clean), in order,
    cached like the CLIP features."""
    name = cfg.seg_model.replace("/", "__") + f"__map{MAP_SIZE}" + view_suffix(view)
    return cached(
        Path(cfg.cache_dir) / f"{name}.npz",
        df,
        lambda: class_maps(
            cfg.seg_model,
            df["image_path"].tolist(),
            cfg.batch_size,
            cfg.num_workers,
            view=view,
        ),
    )
