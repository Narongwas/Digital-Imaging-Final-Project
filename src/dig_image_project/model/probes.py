"""Classifiers on frozen CLIP features: the MLP probe and the linear probe (the MLP without hidden
layers), each tuned by grid search."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision
from sklearn.metrics import accuracy_score, f1_score, recall_score
from torch import nn

from dig_image_project.config import Config
from dig_image_project.model.encoder import DEVICE


def mlp_heads(cfg: Config, head: str = "mlp") -> dict[str, float]:
    """One head per `mlp_logit_adjust_tau` value of a probe head (linear_probe, mlp, mlp_seg,
    mlp_seg_cnn): head name (mlp_tau0, mlp_tau1, mlp_seg_tau0, ...) -> tau."""
    return {f"{head}_tau{tau:g}": tau for tau in cfg.mlp_logit_adjust_tau}


def head_encoder(cfg: Config, head: str) -> str:
    """The encoder saved with a head and checked on loading: clip_model, plus "+<seg_model>"
    for mlp_seg, whose input is the CLIP features followed by the class shares, and
    "+<seg_model>+cnn" for mlp_seg_cnn."""
    if head == "mlp_seg_cnn":
        return f"{cfg.clip_model}+{cfg.seg_model}+cnn"
    if head == "mlp_seg":
        return f"{cfg.clip_model}+{cfg.seg_model}"
    return cfg.clip_model


def head_file(head: str) -> str:
    """Where train saves a trained head and evaluate loads it, inside <output_dir>."""
    return f"clip_vitl14_{head}_probe.pt"


cross_entropy = nn.CrossEntropyLoss(reduction="mean")


class MLPProbe(nn.Module):
    # Same layer layout as the released GeoSEAN probe, so its weights load unchanged.
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dim=256,
        num_layers=1,
        dropout=0.2,
        activation="gelu",
    ):
        super().__init__()
        act = {"gelu": nn.GELU, "relu": nn.ReLU, "silu": nn.SiLU}[activation]
        layers = [nn.LayerNorm(input_dim)]
        for i in range(num_layers):
            layers += [
                nn.Linear(hidden_dim if i else input_dim, hidden_dim),
                act(),
                nn.Dropout(dropout),
            ]
        # num_layers=0 is the linear_probe head: LayerNorm, then one linear layer.
        layers.append(nn.Linear(hidden_dim if num_layers else input_dim, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SegCNNProbe(nn.Module):
    """The mlp_seg_cnn head: MLPProbe on the CLIP features followed by a MobileNetV3-Small's
    576-d embedding of the seg map. The MobileNet (0.9M weights, a ResNet-18 has 11.7M), trained
    from scratch with the MLP, reads each pixel's class as a learned 16-d vector and runs in bf16."""

    def __init__(self, input_dim: int, num_classes: int, **mlp_kwargs):
        super().__init__()
        self.embed = nn.Embedding(256, 16)  # any class id a uint8 map can hold
        self.cnn = torchvision.models.mobilenet_v3_small()  # random weights
        self.cnn.features[0][0] = nn.Conv2d(
            16, 16, 3, 2, 1, bias=False
        )  # 16 channels in, not RGB
        self.cnn.classifier = nn.Identity()  # the pooled 576-d features
        self.mlp = MLPProbe(input_dim + 576, num_classes, **mlp_kwargs)

    def forward(self, x: torch.Tensor, maps: torch.Tensor) -> torch.Tensor:
        with torch.autocast(x.device.type, dtype=torch.bfloat16):
            z = self.cnn(self.embed(maps.long()).permute(0, 3, 1, 2))
        return self.mlp(torch.cat([x, z.float()], 1))


@dataclass
class MLPClassifier:
    """MLPProbe (or SegCNNProbe) plus the train-split standardization of its input features.
    Its X is the features, or for SegCNNProbe the pair (features, seg maps)."""

    model: MLPProbe | SegCNNProbe
    model_kwargs: dict
    mean: np.ndarray
    std: np.ndarray

    @torch.no_grad()
    def logits(self, x: torch.Tensor, maps: torch.Tensor | None = None) -> torch.Tensor:
        """Eval-mode logits of standardized features x (and seg maps), 1024 rows at a time: the
        CNN on all 75k val images at once would not fit on the GPU."""
        self.model.eval()
        return torch.cat(
            [
                self.model(
                    x[i : i + 1024], *([] if maps is None else [maps[i : i + 1024]])
                )
                for i in range(0, len(x), 1024)
            ]
        )

    def predict_proba(self, X) -> np.ndarray:
        X, maps = X if isinstance(X, tuple) else (X, None)
        x = torch.as_tensor(
            (X - self.mean) / self.std, dtype=torch.float32, device=DEVICE
        )
        maps = None if maps is None else torch.as_tensor(maps, device=DEVICE)
        return self.logits(x, maps).softmax(-1).cpu().numpy()

    def predict(self, X) -> np.ndarray:
        return self.predict_proba(X).argmax(1)

    def save(self, path: Path, class_names: list[str], encoder: str) -> None:
        """Write the format of GeoSEAN's released clip_vitl14_mlp_probe.pt."""
        torch.save(
            {
                "state_dict": {k: v.cpu() for k, v in self.model.state_dict().items()},
                "feature_mean": torch.as_tensor(self.mean, dtype=torch.float32),
                "feature_std": torch.as_tensor(self.std, dtype=torch.float32),
                "params": {"model_kwargs": self.model_kwargs},
                "class_names": list(class_names),
                "encoder": encoder,
                "probe": "mlp_grid_search_probe",
            },
            path,
        )

    @classmethod
    def load(cls, path: str) -> tuple[MLPClassifier, list[str], str]:
        """Return (classifier, class_names, encoder name). Also reads the released GeoSEAN probe."""
        saved = torch.load(path, map_location="cpu", weights_only=True)
        mean, std = saved["feature_mean"].numpy(), saved["feature_std"].numpy()
        kwargs = saved["params"]["model_kwargs"]
        probe = SegCNNProbe if "embed.weight" in saved["state_dict"] else MLPProbe
        model = probe(mean.shape[-1], len(saved["class_names"]), **kwargs)
        model.load_state_dict(saved["state_dict"])
        return (
            cls(model.to(DEVICE), kwargs, mean, std),
            list(saved["class_names"]),
            saved["encoder"],
        )


def _from_spec(module, spec: dict, *args, **kwargs):
    """module.<spec["name"]>(*args, **kwargs, **other spec keys), e.g. torch.optim.AdamW."""
    spec = dict(spec)
    return getattr(module, spec.pop("name"))(*args, **kwargs, **spec)


def macro_scores(y_true, y_pred) -> dict[str, float]:
    """Balanced accuracy (mean recall per country) and macro F1, over the countries in y_true
    only: a split may lack some, and those would otherwise count as 0."""
    present = np.unique(y_true)
    return {
        "balanced_accuracy": recall_score(
            y_true, y_pred, labels=present, average="macro", zero_division=0
        ),
        "macro_f1": f1_score(
            y_true, y_pred, labels=present, average="macro", zero_division=0
        ),
    }


def logit_adjustment(y_train, num_classes: int, tau: float) -> torch.Tensor:
    """tau * log(prior) per class, prior = its share of y_train. Added to the logits in the
    training loss only (Menon et al., "Long-tail learning via logit adjustment", arXiv
    2007.07314), it favours rare classes at prediction time. tau = 0 is plain cross-entropy."""
    counts = torch.bincount(torch.as_tensor(y_train), minlength=num_classes)
    # clamp: a class missing from train gets a finite offset, so tau = 0 stays exactly 0.
    return tau * (counts / counts.sum()).clamp(min=1e-12).log()


def fit_mlp(
    cfg: Config,
    params: dict,
    X_train,
    y_train,
    X_val,
    y_val,
    num_classes: int,
    tau: float,
    shares_from: int | None = None,
) -> MLPClassifier:
    """Cross-entropy on the logits plus `logit_adjustment` (tau, one `mlp_logit_adjust_tau` value), with
    `mlp_optimizer` and `mlp_scheduler`; steps ReduceLROnPlateau with validation loss; keeps the
    epoch with the best validation balanced accuracy, stops after `mlp_patience` without one.
    X_train and X_val are features (MLPProbe) or (features, seg maps) pairs (SegCNNProbe), a map
    per feature row. Columns from shares_from on (mlp_seg's class shares) share one std."""
    torch.manual_seed(cfg.seed)
    kwargs = {k: v for k, v in params.items() if k != "lr"}
    (X_train, maps), (X_val, maps_val) = [
        X if isinstance(X, tuple) else (X, None) for X in (X_train, X_val)
    ]
    probe = MLPProbe if maps is None else SegCNNProbe
    if maps is not None:  # uint8, 2.9 GB for 360k train images and one view at 64 x 64
        maps, maps_val = (torch.as_tensor(m, device=DEVICE) for m in (maps, maps_val))
    # Standardized on the device and in place: numpy would hold two more copies of the
    # (augmented, several GB) train features in RAM. torch.tensor copies, so X_train is untouched.
    # fp16 (cast per batch): half the GPU memory of fp32, which mlp_seg_cnn's maps and CNN share.
    x = torch.tensor(X_train, dtype=torch.float16, device=DEVICE)
    # Mean and std in fp32, a block of rows at a time: all of x in fp32 would not fit either.
    blocks = x.split(1 << 16)
    mean = sum(b.float().sum(0, keepdim=True) for b in blocks) / len(x)
    std = (
        sum(((b.float() - mean) ** 2).sum(0, keepdim=True) for b in blocks) / len(x)
    ).sqrt()
    if shares_from is not None:
        # The shares are on one scale; a per-class std would blow a class rare in train up to
        # |z| in the thousands, swamping the MLP's input LayerNorm. Pooled std of the block:
        # its variance is the mean per-column variance plus the variance of the column means.
        m, s = mean[:, shares_from:], std[:, shares_from:]
        std[:, shares_from:] = (s**2 + (m - m.mean()) ** 2).mean().sqrt()
    std += 1e-6
    x.sub_(mean).div_(std)
    mean, std = mean.float().cpu().numpy(), std.float().cpu().numpy()
    clf = MLPClassifier(
        probe(X_train.shape[1], num_classes, **kwargs).to(DEVICE), kwargs, mean, std
    )
    y = torch.tensor(y_train, device=DEVICE)
    x_val = torch.as_tensor((X_val - mean) / std, dtype=torch.float32, device=DEVICE)
    y_val_t = torch.tensor(y_val, device=DEVICE)
    adjust = logit_adjustment(y_train, num_classes, tau).to(DEVICE)
    optimizer = _from_spec(
        torch.optim, cfg.mlp_optimizer, clf.model.parameters(), lr=params["lr"]
    )
    scheduler = (
        _from_spec(torch.optim.lr_scheduler, cfg.mlp_scheduler, optimizer)
        if cfg.mlp_scheduler
        else None
    )
    best_bal, best_state, bad_epochs = -1.0, None, 0
    for epoch in range(1, cfg.mlp_max_epochs + 1):
        clf.model.train()
        train_loss = 0.0
        for idx in torch.randperm(len(x)).split(cfg.mlp_batch_size):
            inputs = [x[idx].float()] + ([] if maps is None else [maps[idx]])
            loss = cross_entropy(clf.model(*inputs) + adjust, y[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.detach() * len(idx)  # stays on GPU: no sync per batch
        with torch.no_grad():
            logits = clf.logits(x_val, maps_val)
            val_loss = cross_entropy(logits + adjust, y_val_t).item()
            pred = logits.argmax(1)
            val_acc = (pred == y_val_t).float().mean().item()
        val_bal = macro_scores(y_val, pred.cpu().numpy())["balanced_accuracy"]
        print(
            f"  epoch {epoch:3d}  train_loss {train_loss.item() / len(x):.4f}"
            f"  val_loss {val_loss:.4f}  val_acc {val_acc:.4f}  val_bal_acc {val_bal:.4f}"
            f"  lr {optimizer.param_groups[0]['lr']:.1e}"
            + ("  *best" if val_bal > best_bal else "")
        )
        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(val_loss)
        elif scheduler:
            scheduler.step()
        if val_bal > best_bal:
            best_bal, best_state, bad_epochs = (
                val_bal,
                {k: v.clone() for k, v in clf.model.state_dict().items()},
                0,
            )
        else:
            bad_epochs += 1
            if cfg.mlp_patience is not None and bad_epochs >= cfg.mlp_patience:
                break
    clf.model.load_state_dict(best_state)
    return clf


def grid_search(
    name: str, candidates, fit: Callable[[dict], object], X_val, y_val, output_dir: Path
):
    """Fit every candidate; return the one with the best validation balanced accuracy at 4 decimals, ties by macro F1.

    Writes every candidate's validation scores to <output_dir>/<name>_grid_search.csv.
    """
    rows, best = [], None
    for i, params in enumerate(candidates, 1):
        model = fit(params)
        pred = model.predict(X_val)
        row = {
            **params,
            "val_accuracy": accuracy_score(y_val, pred),
            **{f"val_{k}": v for k, v in macro_scores(y_val, pred).items()},
        }
        rows.append(row)
        print(f"{name} {i}: {row}")
        key = (round(row["val_balanced_accuracy"], 4), row["val_macro_f1"])
        if best is None or key > best[0]:
            best = (key, model, params)
    pd.DataFrame(rows).to_csv(output_dir / f"{name}_grid_search.csv", index=False)
    print(f"{name} selected: {best[2]}")
    return best[1]
