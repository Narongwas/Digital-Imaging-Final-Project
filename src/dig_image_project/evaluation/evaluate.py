"""Evaluation: score the heads in `heads` on the test split.

`evaluate` loads the heads that `train` saved in <output_dir> (`mlp` = mlp_tau<tau> for each
`mlp_logit_adjust_tau` value, `linear_probe` = linear_probe_tau<tau>, `mlp_seg` = mlp_seg_tau<tau>,
`mlp_seg_cnn` = mlp_seg_cnn_tau<tau>); `train` calls write_reports directly after fitting. Outputs in <output_dir>: results.csv (test top-1 and top-5 accuracy
weighted precision/recall/F1, balanced accuracy and macro F1 per head) and, per head, <head>_classification_report.txt,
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
    top_k_accuracy_score,
)

from dig_image_project.config import Config
from dig_image_project.data.dataset import load_features
from dig_image_project.model.encoder import zero_shot
from dig_image_project.model.probes import (
    MLPClassifier,
    head_encoder,
    head_file,
    macro_scores,
    mlp_heads,
)


def scores(y_true: np.ndarray, proba: np.ndarray) -> dict[str, float]:
    """proba: probabilities, columns in label order 0..K-1."""
    y_pred = proba.argmax(1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    return {
        "top1_accuracy": accuracy_score(y_true, y_pred),
        # labels: the test split may lack some countries, so name every column.
        "top5_accuracy": top_k_accuracy_score(
            y_true, proba, k=5, labels=np.arange(proba.shape[1])
        ),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        **macro_scores(y_true, y_pred),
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
        rows.append({"head": head, **scores(y_test, proba)})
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
    countries, parts, X, y, model, extra = load_features(cfg)
    class_names = countries["country_code"].tolist()
    probas = {}
    for head in cfg.heads:
        if head == "zero_shot":
            probas[head] = zero_shot(cfg, model, countries, X["test"])
            continue
        X_test = X["test"]
        if head == "mlp_seg_cnn":
            X_test = (X_test, extra[head]["test"])
        elif head in extra:
            X_test = np.hstack([X_test, extra[head]["test"]])
        for name in mlp_heads(cfg, head):
            clf, saved_classes, encoder = MLPClassifier.load(out / head_file(name))
            if (saved_classes, encoder) != (class_names, head_encoder(cfg, head)):
                raise ValueError(
                    f"{name} head was trained on {encoder} features with classes {saved_classes}, "
                    f"but the config uses {head_encoder(cfg, head)} and {class_names}"
                )
            probas[name] = clf.predict_proba(X_test)
    return write_reports(probas, class_names, parts["test"], y["test"], out)
