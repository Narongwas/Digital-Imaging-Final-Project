"""Training pipeline: split -> CLIP features -> fit the heads in `heads` -> evaluation.

Writes split_{train,val,test}.csv, <head>_grid_search.csv and the trained heads
(clip_vitl14_mlp_probe.pt, lightgbm_head.pkl) to <output_dir>, then the evaluation outputs
(see evaluation/evaluate.py).
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import ParameterGrid

from dig_image_project.config import Config
from dig_image_project.data.dataset import load_features
from dig_image_project.evaluation.evaluate import write_reports
from dig_image_project.model.encoder import zero_shot
from dig_image_project.model.probes import (
    HEAD_FILES,
    fit_lightgbm,
    fit_mlp,
    grid_search,
    save_lightgbm,
)


def run(cfg: Config) -> pd.DataFrame:
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    countries, parts, X, y, model = load_features(cfg)
    class_names = countries["country_code"].tolist()
    for name, part in parts.items():
        part.to_csv(out / f"split_{name}.csv", index=False)

    # Test-split probabilities per head; columns are labels 0..K-1 (every country is in train).
    probas = {}
    for head in cfg.heads:
        if head == "zero_shot":
            probas[head] = zero_shot(cfg, model, countries, X["test"])
            continue
        if head == "lightgbm":
            clf = grid_search(
                "lightgbm",
                ParameterGrid(cfg.lightgbm_grid),
                lambda p: fit_lightgbm(cfg, p, X["train"], y["train"]),
                X["val"],
                y["val"],
                out,
            )
            save_lightgbm(clf, out / HEAD_FILES[head], class_names, cfg.clip_model)
        else:
            clf = grid_search(
                "mlp",
                ParameterGrid(cfg.mlp_grid),
                lambda p: fit_mlp(
                    cfg, p, X["train"], y["train"], X["val"], y["val"], len(class_names)
                ),
                X["val"],
                y["val"],
                out,
            )
            clf.save(out / HEAD_FILES[head], class_names, cfg.clip_model)
        probas[head] = clf.predict_proba(X["test"])

    return write_reports(probas, class_names, parts["test"], y["test"], out)
