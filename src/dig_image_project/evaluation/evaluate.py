"""Evaluation: score the heads in `heads` on the test split.

`evaluate` loads the heads that `train` saved in <output_dir>; `train` calls write_reports
directly after fitting. Outputs in <output_dir>: results.csv (test accuracy and weighted
precision/recall/F1 per head) and, per head, <head>_classification_report.txt,
<head>_confusion_matrix.csv and <head>_test_predictions.csv.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from dig_image_project.config import Config
from dig_image_project.data import load_metadata, split
from dig_image_project.encoder import cached_image_features, load_clip, zero_shot_proba
from dig_image_project.probes import load_head

# Where train saves each trained head and evaluate loads it, inside <output_dir>.
HEAD_FILES = {"mlp": "clip_vitl14_mlp_probe.pt", "lightgbm": "lightgbm_head.pkl"}


def prepare(cfg: Config):
    """Return (countries, splits, X, y, CLIP model): metadata, split and CLIP features per split."""
    df = load_metadata(cfg.data_dir)
    countries = df.drop_duplicates("label").sort_values("label")
    if countries["label"].tolist() != list(range(len(countries))):
        raise ValueError(
            "metadata.csv labels must be 0..K-1 with one country per label"
        )
    parts = dict(zip(("train", "val", "test"), split(df)))
    for name, part in parts.items():
        if part.empty:
            raise ValueError(
                f"The {name} split is empty: raise num_images and run prepare-data again"
            )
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
    return countries, parts, X, y, model


def zero_shot(cfg: Config, model, countries: pd.DataFrame, X: np.ndarray) -> np.ndarray:
    names = countries["country_name"].tolist()
    return zero_shot_proba(model, cfg.clip_model, X, names, cfg.zero_shot_templates)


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


def write_reports(
    probas: dict[str, np.ndarray],
    class_names: list[str],
    test: pd.DataFrame,
    y_test: np.ndarray,
    out: Path,
) -> pd.DataFrame:
    """Write results.csv and each head's report, predictions and confusion matrix.

    probas maps head -> test-split probabilities, columns in label order 0..K-1.
    """
    labels = range(len(class_names))
    rows = []
    for head, proba in probas.items():
        pred = proba.argmax(1)
        rows.append({"head": head, **scores(y_test, pred)})
        report = classification_report(
            y_test,
            pred,
            labels=labels,
            target_names=class_names,
            digits=4,
            zero_division=0,
        )
        (out / f"{head}_classification_report.txt").write_text(report)
        pd.DataFrame(
            {
                "file_name": test["file_name"].to_numpy(),
                "true": test["country_code"].to_numpy(),
                "pred": np.array(class_names)[pred],
                "confidence": proba.max(1),
            }
        ).to_csv(out / f"{head}_test_predictions.csv", index=False)

        # Image counts, rows = true country, columns = predicted (a ~200-class plot is unreadable).
        pd.DataFrame(
            confusion_matrix(y_test, pred, labels=labels),
            index=class_names,
            columns=class_names,
        ).to_csv(out / f"{head}_confusion_matrix.csv", index_label="true")

    results = pd.DataFrame(rows)
    results.to_csv(out / "results.csv", index=False)
    print(results.to_string(index=False, float_format="{:.4f}".format))
    print("Outputs written to", out)
    return results


def evaluate(cfg: Config) -> pd.DataFrame:
    """Score the saved heads (and zero-shot) on the test split, without retraining."""
    out = Path(cfg.output_dir)
    countries, parts, X, y, model = prepare(cfg)
    class_names = countries["country_code"].tolist()
    probas = {}
    for head in cfg.heads:
        if head == "zero_shot":
            probas[head] = zero_shot(cfg, model, countries, X["test"])
            continue
        clf, saved_classes, encoder = load_head(out / HEAD_FILES[head])
        if (saved_classes, encoder) != (class_names, cfg.clip_model):
            raise ValueError(
                f"{head} head was trained on {encoder} features with classes {saved_classes}, "
                f"but the config uses {cfg.clip_model} and {class_names}"
            )
        probas[head] = clf.predict_proba(X["test"])
    return write_reports(probas, class_names, parts["test"], y["test"], out)
