"""Checks for the MLP's logit adjustment and the per-country scores, on made-up labels.

Run: uv run python tests/test_probes.py (pytest also collects the test_ functions).
"""

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score

from dig_image_project.model.probes import logit_adjustment, macro_scores


def test_logit_adjustment_is_tau_log_prior():
    y = np.array([0, 0, 0, 1])  # shares 3/4 and 1/4; class 2 is missing
    # tau = 0: no offset, so the loss is plain cross-entropy
    assert torch.equal(logit_adjustment(y, 3, 0.0), torch.zeros(3))
    adjust = logit_adjustment(y, 3, 2.0)
    assert torch.allclose(adjust[:2], 2 * torch.tensor([0.75, 0.25]).log())
    assert adjust[2].isfinite()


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
