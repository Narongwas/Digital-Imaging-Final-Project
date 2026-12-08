"""Frozen CLIP encoder: pooled image features (cached on disk) and the zero-shot baseline."""

import hashlib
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


def load_clip(name: str) -> tuple[CLIPModel, CLIPImageProcessor]:
    model = CLIPModel.from_pretrained(name).eval().to(DEVICE)
    return model, CLIPImageProcessor.from_pretrained(name)


# Train-image augmentations by their name in config.yaml `augment`, each given the encoder's input
# size. No horizontal flip: it would swap the side of the road traffic drives on, a country cue.
AUGMENTATIONS = {
    "crop": lambda size: v2.RandomResizedCrop(size, scale=(0.5, 1.0)),
    "color_jitter": lambda size: v2.ColorJitter(brightness=0.2, contrast=0.2),
    # 9 px holds +-2 sigma at sigma 2. A 3 px kernel cuts the Gaussian off: on these 512 px high
    # images, sigma 1 and 2 then blur the 336 px input alike, barely (PSNR 40 and 39 dB).
    "gaussian_blur": lambda size: v2.GaussianBlur(kernel_size=9, sigma=(0.1, 2.0)),
}


def augmentation(names: list[str], size: int) -> v2.Compose:
    """The `augment` transforms, applied in the order named."""
    return v2.Compose([AUGMENTATIONS[name](size) for name in names])


def _load_batch(
    processor: CLIPImageProcessor, paths: list[str], augment: v2.Compose | None = None
) -> torch.Tensor:
    images = [Image.open(p).convert("RGB") for p in paths]
    if augment is not None:
        images = [augment(image) for image in images]
    # The processor still resizes, crops and normalizes, so augmented and clean images match in form.
    return processor(images=images, return_tensors="pt")["pixel_values"]


@torch.no_grad()
def image_features(
    model: CLIPModel,
    processor,
    paths: list[str],
    batch_size=32,
    num_workers=0,
    augment: v2.Compose | None = None,
) -> np.ndarray:
    """Pooled output of the vision tower (1024-d for ViT-L/14), as GeoSEAN's probes expect."""
    loader = DataLoader(
        paths,
        batch_size=batch_size,
        num_workers=num_workers,
        collate_fn=partial(_load_batch, processor, augment=augment),
    )
    # fp16 runs on the tensor cores, several times faster than fp32; CLIP itself was trained in fp16.
    with torch.autocast(DEVICE, dtype=torch.float16, enabled=DEVICE == "cuda"):
        batches = [
            model.vision_model(pixel_values=x.to(DEVICE))
            .pooler_output.float()
            .cpu()
            .numpy()
            for x in tqdm(loader, desc="CLIP features")
        ]
    return np.concatenate(batches)


def cached_image_features(
    model: CLIPModel,
    processor,
    df: pd.DataFrame,
    cache_dir: str,
    clip_name: str,
    batch_size: int,
    num_workers: int,
    augment_view: int | None = None,
    augment: list[str] = (),
) -> np.ndarray:
    """Features for every row of df, in order; augment_view n gives the nth random view through
    the `augment` transforms, in a cache file of its own. Recomputes all of them when the cache
    misses a file."""
    # shortcut: the cache is keyed by file name only; delete it if the images change.
    name = clip_name.replace("/", "__")
    transform = None
    if augment_view is not None:
        transform = augmentation(augment, processor.crop_size["height"])
        # The transforms and their settings name the file: changing them computes new features.
        digest = hashlib.sha1(repr(transform).encode()).hexdigest()[:8]
        name += f"__aug{augment_view}_{'+'.join(augment)}_{digest}"
        torch.manual_seed(augment_view)  # the same view on a rerun
    path = Path(cache_dir) / f"{name}.npz"
    if path.exists():
        cache = np.load(path)
        index = {name: i for i, name in enumerate(cache["file_names"])}
        if all(name in index for name in df["file_name"]):
            print("Loaded cached features:", path)
            return cache["features"][[index[name] for name in df["file_name"]]]
    features = image_features(
        model,
        processor,
        df["image_path"].tolist(),
        batch_size,
        num_workers,
        augment=transform,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, file_names=df["file_name"].to_numpy(dtype=str), features=features)
    return features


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
    images = F.normalize(
        model.visual_projection(torch.as_tensor(features, device=DEVICE)), dim=-1
    )
    logits = model.logit_scale.exp() * images @ torch.stack(classes).T
    return logits.softmax(-1).cpu().numpy()


def zero_shot(cfg: Config, model, countries: pd.DataFrame, X: np.ndarray) -> np.ndarray:
    names = countries["country_name"].tolist()
    return zero_shot_proba(model, cfg.clip_model, X, names, cfg.zero_shot_templates)
