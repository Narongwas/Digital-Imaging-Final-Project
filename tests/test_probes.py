"""Checks for the MLP's logit adjustment and the per-country scores, on made-up labels.

Run: uv run python tests/test_probes.py (pytest also collects the test_ functions).
"""

import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score

from dig_image_project.model.probes import (
    MLPClassifier,
    fit_mlp,
    head_encoder,
    head_file,
    logit_adjustment,
    macro_scores,
    mlp_heads,
)


def test_logit_adjustment_is_tau_log_prior():
    y = np.array([0, 0, 0, 1])  # shares 3/4 and 1/4; class 2 is missing
    # tau = 0: no offset, so the loss is plain cross-entropy
    assert torch.equal(logit_adjustment(y, 3, 0.0), torch.zeros(3))
    adjust = logit_adjustment(y, 3, 2.0)
    assert torch.allclose(adjust[:2], 2 * torch.tensor([0.75, 0.25]).log())
    assert adjust[2].isfinite()


def test_one_mlp_head_per_tau():
    heads = mlp_heads(SimpleNamespace(mlp_logit_adjust_tau=[0, 1, 0.5]))
    assert heads == {"mlp_tau0": 0, "mlp_tau1": 1, "mlp_tau0.5": 0.5}
    assert head_file("mlp_tau1") == "clip_vitl14_mlp_tau1_probe.pt"
    cfg = SimpleNamespace(
        mlp_logit_adjust_tau=[0, 1], clip_model="c/C", seg_model="s/S"
    )
    assert list(mlp_heads(cfg, "mlp_seg")) == ["mlp_seg_tau0", "mlp_seg_tau1"]
    assert (
        head_encoder(cfg, "mlp") == "c/C" and head_encoder(cfg, "mlp_seg") == "c/C+s/S"
    )
    assert head_encoder(cfg, "mlp_seg_cnn") == "c/C+s/S+cnn"
    assert head_encoder(cfg, "linear_probe") == "c/C"


def test_class_shares_share_one_std():
    rng = np.random.default_rng(0)
    shares = np.zeros((100, 3))
    shares[:, 0] = rng.uniform(size=100)
    shares[:, 1] = 1 - shares[:, 0]
    shares[0, 2] = 0.01  # a class in one train image: its own std would be ~0.001
    X = np.hstack([rng.normal(size=(100, 2)), shares]).astype(np.float32)
    y = np.arange(100) % 2
    cfg = SimpleNamespace(
        seed=0,
        mlp_batch_size=50,
        mlp_max_epochs=1,
        mlp_patience=None,
        mlp_optimizer={"name": "AdamW"},
        mlp_scheduler=None,
    )
    params = {"hidden_dim": 8, "num_layers": 1, "lr": 1e-3}
    clf = fit_mlp(cfg, params, X, y, X, y, 2, 0.0, shares_from=2)
    assert np.allclose(clf.std[0, 2:], X[:, 2:].std() + 1e-6, rtol=1e-4)
    assert np.allclose(clf.std[0, :2], X[:, :2].std(0) + 1e-6, rtol=1e-4)


def test_seg_cnn_fits_and_reloads():
    rng = np.random.default_rng(0)
    n, views = 12, 2  # each clean image and one augmented view, a map for each
    X = rng.normal(size=(n * views, 8)).astype(np.float32)
    maps = rng.integers(0, 150, size=(n * views, 32, 32), dtype=np.uint8)
    y = np.tile(np.arange(n) % 3, views)
    cfg = SimpleNamespace(
        seed=0,
        mlp_batch_size=5,
        mlp_max_epochs=2,
        mlp_patience=None,
        mlp_optimizer={"name": "AdamW"},
        mlp_scheduler=None,
    )
    params = {"hidden_dim": 16, "num_layers": 1, "lr": 1e-3}
    clf = fit_mlp(cfg, params, (X, maps), y, (X[:n], maps[:n]), y[:n], 3, 1.0)
    proba = clf.predict_proba((X[:n], maps[:n]))
    assert proba.shape == (n, 3) and np.allclose(proba.sum(1), 1, atol=1e-5)
    with tempfile.TemporaryDirectory() as tmp:
        clf.save(Path(tmp) / "p.pt", ["a", "b", "c"], "c/C+s/S+cnn")
        loaded, classes, encoder = MLPClassifier.load(Path(tmp) / "p.pt")
    assert (classes, encoder) == (["a", "b", "c"], "c/C+s/S+cnn")
    assert np.allclose(loaded.predict_proba((X[:n], maps[:n])), proba, atol=1e-5)


def test_linear_probe_is_one_linear_layer_and_reloads():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 8)).astype(np.float32)
    y = np.arange(30) % 3
    cfg = SimpleNamespace(
        seed=0,
        mlp_batch_size=10,
        mlp_max_epochs=2,
        mlp_patience=None,
        mlp_optimizer={"name": "AdamW"},
        mlp_scheduler=None,
    )
    clf = fit_mlp(cfg, {"num_layers": 0, "lr": 1e-3}, X, y, X, y, 3, 1.0)
    linear = [m for m in clf.model.modules() if isinstance(m, torch.nn.Linear)]
    assert [(m.in_features, m.out_features) for m in linear] == [(8, 3)]
    with tempfile.TemporaryDirectory() as tmp:
        clf.save(Path(tmp) / "p.pt", ["a", "b", "c"], "c/C")
        loaded, _, _ = MLPClassifier.load(Path(tmp) / "p.pt")
    assert np.allclose(loaded.predict_proba(X), clf.predict_proba(X), atol=1e-5)


def test_macro_scores_count_only_classes_in_the_split():
    y_true = np.array([0, 0, 1, 1, 1, 2])
    y_pred = np.array([0, 1, 1, 1, 3, 2])  # 3 is predicted but not in this split
    scores = macro_scores(y_true, y_pred)
    assert np.isclose(
        scores["balanced_accuracy"], balanced_accuracy_score(y_true, y_pred)
    )
    assert np.isclose(scores["macro_f1"], (2 / 3 + 2 / 3 + 1) / 3)  # class 3 left out


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
