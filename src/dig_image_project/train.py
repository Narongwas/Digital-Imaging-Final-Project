"""Training pipeline: split -> CLIP features -> zero-shot, LightGBM and MLP -> test metrics.

Outputs in <output_dir>: split_{train,val,test}.csv, {lightgbm,mlp}_grid_search.csv,
results.csv (test accuracy and weighted precision/recall/F1 per classifier),
classification_report.txt, confusion_matrix.png and test_predictions.csv for the MLP,
and the MLP probe clip_vitl14_mlp_probe.pt.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    precision_recall_fscore_support,
)
from sklearn.model_selection import ParameterGrid

from dig_image_project.config import Config
from dig_image_project.data import load_metadata, split
from dig_image_project.encoder import (
    cached_image_features,
    load_clip,
    zero_shot_predict,
)
from dig_image_project.probes import fit_lightgbm, fit_mlp, grid_search


def scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def run(cfg: Config) -> pd.DataFrame:
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    df = load_metadata(cfg.data_dir)
    countries = df.drop_duplicates("label").sort_values("label")
    if countries["label"].tolist() != list(range(len(countries))):
        raise ValueError(
            "metadata.csv labels must be 0..K-1 with one country per label"
        )
    class_names = countries["country_code"].tolist()
    parts = dict(zip(("train", "val", "test"), split(df, cfg)))
    for name, part in parts.items():
        if part.empty:
            raise ValueError(
                f"The {name} split is empty: too few images or sequence groups per country and source"
            )
        part.to_csv(out / f"split_{name}.csv", index=False)
        print(f"{name}: {len(part)} images")

    model, processor = load_clip(cfg.clip_model)
    features = cached_image_features(
        model,
        processor,
        df,
        cfg.cache_dir,
        cfg.clip_model,
        cfg.batch_size,
        cfg.num_workers,
    )
    X = {name: features[part.index.to_numpy()] for name, part in parts.items()}
    y = {name: part["label"].to_numpy() for name, part in parts.items()}

    predictions = {
        "zero_shot": zero_shot_predict(
            model,
            cfg.clip_model,
            X["test"],
            countries["country_name"].tolist(),
            cfg.zero_shot_templates,
        )
    }
    lightgbm = grid_search(
        "lightgbm",
        ParameterGrid(cfg.lightgbm_grid),
        lambda p: fit_lightgbm(cfg, p, X["train"], y["train"]),
        X["val"],
        y["val"],
        out,
    )
    predictions["lightgbm"] = lightgbm.predict(X["test"])
    mlp = grid_search(
        "mlp",
        ParameterGrid(cfg.mlp_grid),
        lambda p: fit_mlp(
            cfg, p, X["train"], y["train"], X["val"], y["val"], len(class_names)
        ),
        X["val"],
        y["val"],
        out,
    )
    proba = mlp.predict_proba(X["test"])
    predictions["mlp"] = proba.argmax(1)

    results = pd.DataFrame(
        [{"classifier": k, **scores(y["test"], p)} for k, p in predictions.items()]
    )
    results.to_csv(out / "results.csv", index=False)
    print(results.to_string(index=False, float_format="{:.4f}".format))

    mlp.save(out / "clip_vitl14_mlp_probe.pt", class_names, cfg.clip_model)
    labels = range(len(class_names))
    report = classification_report(
        y["test"],
        predictions["mlp"],
        labels=labels,
        target_names=class_names,
        digits=4,
        zero_division=0,
    )
    (out / "classification_report.txt").write_text(report)
    test = parts["test"]
    pd.DataFrame(
        {
            "file_name": test["file_name"].to_numpy(),
            "true": test["country_code"].to_numpy(),
            "pred": np.array(class_names)[predictions["mlp"]],
            "confidence": proba.max(1),
        }
    ).to_csv(out / "test_predictions.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 7), constrained_layout=True)
    ConfusionMatrixDisplay.from_predictions(
        y["test"],
        predictions["mlp"],
        labels=labels,
        display_labels=class_names,
        normalize="true",
        values_format=".2f",
        cmap="Blues",
        ax=ax,
    )
    ax.set(
        title="MLP probe on CLIP ViT-L/14 features (row-normalized)",
        xlabel="Predicted country",
        ylabel="True country",
    )
    fig.savefig(out / "confusion_matrix.png", dpi=300)
    plt.close(fig)
    print("Outputs written to", out)
    return results
