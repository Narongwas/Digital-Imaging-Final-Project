"""Frozen CLIP encoder: pooled image features (cached on disk) and the zero-shot baseline."""

import zlib
from collections.abc import Callable
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader
from torchvision.transforms import v2
from tqdm.auto import tqdm
from transformers import AutoTokenizer, CLIPImageProcessor, CLIPModel

from dig_image_project.config import Config

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# The CLIP vision tower's weights: fp16 on the GPU (CLIP itself was trained in fp16).
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32
# No horizontal flip: it would swap the side of the road traffic drives on, a country cue.
AUGMENT = v2.Compose(
    [
        v2.ColorJitter(brightness=0.2, contrast=0.2),
        v2.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
    ]
)


def load_clip(name: str) -> tuple[CLIPModel, CLIPImageProcessor]:
    model = CLIPModel.from_pretrained(name).eval().to(DEVICE)
    if DEVICE == "cuda":
        # fp16 weights, compiled: 36 -> 43 img/s against autocast on an RTX 5060 Laptop. The
        # text tower and visual_projection stay fp32 for zero-shot.
        model.vision_model = torch.compile(model.vision_model.to(DTYPE))
    return model, CLIPImageProcessor.from_pretrained(name)


def view_suffix(view: int | None) -> str:
    """Cache-file suffix of augmented view n ("" for the clean images)."""
    return "" if view is None else f"__view{view}"


def augment(image: Image.Image, path: str, view: int) -> Image.Image:
    """Augmented view `view` of the image at path. Its random draws are seeded by the file name
    and view, so every pass (CLIP, SegFormer) sees the same augmented image."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(zlib.crc32(f"{Path(path).name}:{view}".encode()))
        return AUGMENT(image)


def _load_batch(processor, paths: list[str], view: int | None = None) -> torch.Tensor:
    """Pixel values of the images at paths, augmented view `view` (None = clean)."""
    images = [Image.open(p).convert("RGB") for p in paths]
    if view is not None:
        images = [augment(image, p, view) for image, p in zip(images, paths)]
    # The processor still resizes, crops and normalizes, so augmented and clean images match in form.
    return processor(images=images, return_tensors="pt")["pixel_values"]


@torch.no_grad()
def image_features(
    model: CLIPModel,
    processor,
    paths: list[str],
    batch_size=32,
    num_workers=0,
    view: int | None = None,
) -> np.ndarray:
    """Pooled output of the vision tower (1024-d for ViT-L/14), as GeoSEAN's probes expect, in
    float16: half the RAM, and the probes train on fp16 features. view: see _load_batch."""
    loader = DataLoader(
        paths,
        batch_size=batch_size,
        num_workers=num_workers,
        collate_fn=partial(_load_batch, processor, view=view),
    )
    batches = [
        model.vision_model(pixel_values=x.to(DEVICE, DTYPE))
        .pooler_output.half()
        .cpu()
        .numpy()
        for x in tqdm(loader, desc=f"CLIP features{view_suffix(view)}")
    ]
    return np.concatenate(batches)


def cached(
    path: Path, df: pd.DataFrame, compute: Callable[[], np.ndarray]
) -> np.ndarray:
    """The rows of the npz cache at path for df's file names, in df's order. When the cache misses
    a file, compute() gives the rows for all of df and replaces the cache."""
    # shortcut: the cache is keyed by file name only; delete it if images or the model change.
    if path.exists():
        cache = np.load(path)
        index = {name: i for i, name in enumerate(cache["file_names"])}
        if all(name in index for name in df["file_name"]):
            print("Loaded cached features:", path)
            return cache["features"][[index[name] for name in df["file_name"]]]
    features = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    # Written aside, then renamed: an interrupted write must not leave a broken cache.
    part = path.with_suffix(".part.npz")
    np.savez(part, file_names=df["file_name"].to_numpy(dtype=str), features=features)
    part.replace(path)
    return features


def cached_image_features(
    model: CLIPModel,
    processor,
    df: pd.DataFrame,
    cache_dir: str,
    clip_name: str,
    batch_size: int,
    num_workers: int,
    augment_view: int | None = None,
) -> np.ndarray:
    """Features for every row of df, in order, of augmented view augment_view (None = clean),
    each view in a cache file of its own (delete the view files if AUGMENT changes)."""
    name = clip_name.replace("/", "__") + view_suffix(augment_view)
    return cached(
        Path(cache_dir) / f"{name}.npz",
        df,
        lambda: image_features(
            model,
            processor,
            df["image_path"].tolist(),
            batch_size,
            num_workers,
            view=augment_view,
        ),
    )


@torch.no_grad()
def zero_shot_proba(
    model: CLIPModel,
    clip_name: str,
    features: np.ndarray,
    country_names: list[str],
    templates: list[str],
) -> np.ndarray:
    """Country probabilities from each pooled image feature's similarity to the country prompts (mean of the templates)."""
    tokenizer = AutoTokenizer.from_pretrained(clip_name)
    classes = []
    for country in country_names:
        tokens = tokenizer(
            [t.format(country=country) for t in templates],
            padding=True,
            return_tensors="pt",
        ).to(DEVICE)
        text = F.normalize(
            model.get_text_features(**tokens).pooler_output, dim=-1
        ).mean(0)
        classes.append(F.normalize(text, dim=-1))
    # visual_projection of the pooled output is exactly CLIP's image embedding, so no second image pass.
    features = torch.as_tensor(features, dtype=torch.float32, device=DEVICE)
    images = F.normalize(model.visual_projection(features), dim=-1)
    logits = model.logit_scale.exp() * images @ torch.stack(classes).T
    return logits.softmax(-1).cpu().numpy()


def zero_shot(cfg: Config, model, countries: pd.DataFrame, X: np.ndarray) -> np.ndarray:
    names = countries["country_name"].tolist()
    return zero_shot_proba(model, cfg.clip_model, X, names, cfg.zero_shot_templates)
