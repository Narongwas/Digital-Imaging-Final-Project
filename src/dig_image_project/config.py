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
    split_strategy: str
    train_size: float
    val_size: float
    sequence_group_size: int
    zero_shot_templates: list[str]
    mlp_grid: dict[str, list]
    mlp_batch_size: int
    mlp_weight_decay: float
    mlp_max_epochs: int
    mlp_patience: int
    lightgbm_grid: dict[str, list]


def load_config(path: str) -> Config:
    with open(path) as f:
        return Config(**yaml.safe_load(f))
