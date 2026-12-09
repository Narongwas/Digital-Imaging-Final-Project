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
    seg_model: str
    batch_size: int
    num_workers: int
    augment_views: int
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


HEADS = ("zero_shot", "linear_probe", "mlp", "mlp_seg", "mlp_seg_cnn")


def load_config(path: str) -> Config:
    with open(path) as f:
        cfg = Config(**yaml.safe_load(f))
    if not cfg.heads or set(cfg.heads) - set(HEADS):
        raise ValueError(f"heads must be a non-empty list of {HEADS}, got {cfg.heads}")
    taus = cfg.mlp_logit_adjust_tau
    # Distinct: each value names an MLP head and its files.
    if not isinstance(taus, list) or not taus or len(set(taus)) < len(taus):
        raise ValueError(
            f"mlp_logit_adjust_tau must be a non-empty list of distinct numbers, got {taus}"
        )
    return cfg
