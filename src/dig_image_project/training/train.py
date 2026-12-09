"""Training pipeline: split -> CLIP features -> fit the heads in `heads` -> evaluation.

`mlp` is one head per `mlp_logit_adjust_tau` value (mlp_tau0, mlp_tau1); `linear_probe` likewise
(linear_probe_tau0, ...), the MLP without hidden layers; `mlp_seg` (mlp_seg_tau0, ...) on the CLIP
features plus the class shares of `seg_model`, and `mlp_seg_cnn` (mlp_seg_cnn_tau0, ...) with a
MobileNetV3-Small on the seg maps, trained with the MLP. Writes split_{train,val,test}.csv,
<head>_grid_search.csv and the trained heads (clip_vitl14_<head>_probe.pt) to <output_dir>, then
the evaluation outputs (see evaluation/evaluate.py).
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import ParameterGrid

from dig_image_project.config import Config
from dig_image_project.data.dataset import load_features
from dig_image_project.evaluation.evaluate import write_reports
from dig_image_project.model.encoder import zero_shot
from dig_image_project.model.probes import (
    fit_mlp,
    grid_search,
    head_encoder,
    head_file,
    mlp_heads,
)


def run(cfg: Config) -> pd.DataFrame:
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    countries, parts, X, y, model, extra = load_features(cfg)
    class_names = countries["country_code"].tolist()
    for name, part in parts.items():
        part.to_csv(out / f"split_{name}.csv", index=False)

    # Test-split probabilities per head; columns are labels 0..K-1 (every country is in train).
    probas = {}
    if "zero_shot" in cfg.heads:
        probas["zero_shot"] = zero_shot(cfg, model, countries, X["test"])
    # Free CLIP (1.7 GB): fit_mlp puts all train features on the GPU (and mlp_seg_cnn's maps),
    # and with CLIP there too an 8 GB GPU runs out of memory.
    del model
    for head in cfg.heads:
        if head == "zero_shot":
            continue
        # linear_probe and mlp take X; mlp_seg its class shares after the CLIP features, each
        # split's dropped once copied in (14 GB of RAM is tight); mlp_seg_cnn takes (CLIP
        # features, seg maps) pairs.
        s = extra.pop(head, None)
        shares_from = X["train"].shape[1] if head == "mlp_seg" else None
        if head == "mlp_seg_cnn":
            Xh = {k: (v, s[k]) for k, v in X.items()}
        else:
            Xh = X if s is None else {k: np.hstack([v, s.pop(k)]) for k, v in X.items()}
        # The linear probe has no hidden layer, so of mlp_grid only the learning rate applies.
        grid = (
            {"num_layers": [0], "lr": cfg.mlp_grid["lr"]}
            if head == "linear_probe"
            else cfg.mlp_grid
        )
        for name, tau in mlp_heads(cfg, head).items():
            clf = grid_search(
                name,
                ParameterGrid(grid),
                lambda p, tau=tau, Xh=Xh, shares_from=shares_from: fit_mlp(
                    cfg,
                    p,
                    Xh["train"],
                    y["train"],
                    Xh["val"],
                    y["val"],
                    len(class_names),
                    tau,
                    shares_from,
                ),
                Xh["val"],
                y["val"],
                out,
            )
            clf.save(out / head_file(name), class_names, head_encoder(cfg, head))
            probas[name] = clf.predict_proba(Xh["test"])
        del Xh  # a seg head's copy of the features, several GB

    return write_reports(probas, class_names, parts["test"], y["test"], out)
