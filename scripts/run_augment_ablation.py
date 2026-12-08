"""Augmentation ablation: the MLP head (tau = 1) trained once per augmentation setting below, all
else as in the config, so the scores show what each augmentation adds.
Usage: uv run python scripts/run_augment_ablation.py [config.yaml]
Writes each run to <output_dir>_augment/<setting>/ and the validation and test scores of all of
them to <output_dir>_augment/ablation.csv. Clean features come from the shared cache; each setting
with augmentation is one more CLIP pass over train (then cached too)."""

import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd

from dig_image_project.config import load_config
from dig_image_project.training.train import run

# Most needed first, so a run stopped early still compares the config's default with none.
SETTINGS = {
    "none": [],
    "color_jitter+gaussian_blur": ["color_jitter", "gaussian_blur"],
    "color_jitter": ["color_jitter"],
    "gaussian_blur": ["gaussian_blur"],
}


def main() -> None:
    cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else "config.yaml")
    out = Path(f"{cfg.output_dir}_augment")
    rows = []
    for setting, augment in SETTINGS.items():
        print(f"=== augment: {setting}")
        results = run(
            replace(
                cfg,
                augment=augment,
                augment_views=1 if augment else 0,
                output_dir=str(out / setting),
                heads=["mlp"],
                mlp_logit_adjust_tau=[1],
            )
        )
        # Choose a setting by these validation scores; the test columns are only reported.
        val = (
            pd.read_csv(out / setting / "mlp_tau1_grid_search.csv")
            .sort_values(["val_balanced_accuracy", "val_macro_f1"])
            .filter(like="val_")
            .iloc[-1]
        )
        rows.append(results.assign(augment=setting, **val))
        # Rewritten after every setting, so a stopped run keeps the ones already done.
        table = pd.concat(rows).drop(columns="head").set_index("augment")
        table.to_csv(out / "ablation.csv")
    print(table.round(4).to_string())


# Guarded: on Windows the image-loading worker processes import this file again.
if __name__ == "__main__":
    main()
