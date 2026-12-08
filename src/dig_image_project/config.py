"""Settings loaded from config.yaml. Every field is required; unknown keys are an error."""

from dataclasses import dataclass

import yaml


@dataclass
class Config:
    seed: int
    data_dir: str
    output_dir: str
    cache_dir: str
    clip_model: str
    batch_size: int
    num_workers: int
    augment_views: int
    augment: list[str]
    num_images: int
    train_size: float
    val_size: float
    heads: list[str]
    zero_shot_templates: list[str]
    mlp_grid: dict[str, list]
    mlp_batch_size: int
    mlp_optimizer: dict
    mlp_scheduler: dict | None
    mlp_max_epochs: int
    mlp_patience: int | None
    mlp_logit_adjust_tau: list[float]
    lightgbm_grid: dict[str, list]


HEADS = ("zero_shot", "lightgbm", "mlp")
# Train-image augmentations, built in model/encoder.py (AUGMENTATIONS).
AUGMENTS = ("crop", "color_jitter", "gaussian_blur")


def load_config(path: str) -> Config:
    with open(path) as f:
        cfg = Config(**yaml.safe_load(f))
    if not cfg.heads or set(cfg.heads) - set(HEADS):
        raise ValueError(f"heads must be a non-empty list of {HEADS}, got {cfg.heads}")
    if not isinstance(cfg.augment, list) or set(cfg.augment) - set(AUGMENTS):
        raise ValueError(f"augment must be a list of {AUGMENTS}, got {cfg.augment}")
    if cfg.augment_views and not cfg.augment:
        raise ValueError("augment_views > 0 needs at least one augment")
    taus = cfg.mlp_logit_adjust_tau
    # Distinct: each value names an MLP head and its files.
    if not isinstance(taus, list) or not taus or len(set(taus)) < len(taus):
        raise ValueError(
            f"mlp_logit_adjust_tau must be a non-empty list of distinct numbers, got {taus}"
        )
    return cfg
