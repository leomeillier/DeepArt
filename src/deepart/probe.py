"""linear probes on frozen embeddings, every run tracked with MLflow.

A linear probe measures how much of the information needed for a task is already present
in the features.

- 'style' on artworks with a single style. Artworks filed under several styles are scored
  separately: the prediction counts as correct if it is any of their styles.
- 'artist' on the eligible artists (enough artworks, no conflicting attribution), with the
  seen-artists protocol only.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field

import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from matplotlib.figure import Figure
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    top_k_accuracy_score,
)
from torch import nn

from deepart.config import BaselinesConfig, ProbeConfig, ProbeTask
from deepart.data.clean import SEPARATOR
from deepart.data.split import SPLITS
from deepart.features import features_path, file_sha256, load_features, pick_device


@dataclass
class ProbeData:
    classes: list[str]
    X: dict[str, np.ndarray]
    y: dict[str, np.ndarray]
    # Test artworks with several styles: embeddings and the indices of all their styles
    X_multi: np.ndarray = field(default_factory=lambda: np.empty((0, 0), dtype=np.float32))
    y_multi: list[set[int]] = field(default_factory=list)


def prepare_data(
    manifest: pd.DataFrame, features: np.ndarray, ids: np.ndarray, task: ProbeTask
) -> ProbeData:
    """Align the embeddings with the manifest and build the train/val/test sets of a task"""
    position = pd.Series(np.arange(len(ids)), index=ids)
    missing = ~manifest["artwork_id"].isin(position.index)
    if missing.any():
        raise ValueError(
            f"{int(missing.sum())} artworks of the manifest have no embedding: "
            "run `deepart features extract` again"
        )
    rows = manifest.assign(_row=manifest["artwork_id"].map(position).to_numpy())
    rows = rows[rows[task.protocol].isin(SPLITS)]  # drops artworks excluded from the protocol

    if task.task == "artist":
        rows = rows[rows["artist_eligible"].astype(str).str.lower() == "true"]
        labels, single = rows["artist"], pd.Series(True, index=rows.index)
    else:
        labels, single = rows["styles"], rows["n_styles"].astype(int) == 1

    in_train = single & (rows[task.protocol] == "train")
    classes = sorted(labels[in_train].unique())
    index = {name: i for i, name in enumerate(classes)}

    data = ProbeData(classes=classes, X={}, y={})
    for split in SPLITS:
        mask = single & (rows[task.protocol] == split) & labels.isin(index)
        data.X[split] = features[rows.loc[mask, "_row"].to_numpy()]
        data.y[split] = labels[mask].map(index).to_numpy(dtype=np.int64, copy=True)

    if task.task == "style":
        multi = ~single & (rows[task.protocol] == "test")
        data.X_multi = features[rows.loc[multi, "_row"].to_numpy()]
        data.y_multi = [
            {index[s] for s in styles.split(SEPARATOR) if s in index}
            for styles in rows.loc[multi, "styles"]
        ]
    return data


class LinearProbe(nn.Module):
    def __init__(self, mean: np.ndarray, std: np.ndarray, n_classes: int) -> None:
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32))
        self.linear = nn.Linear(len(mean), n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear((x - self.mean) / self.std)


@torch.no_grad()
def predict_proba(model: nn.Module, X: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    logits = model(torch.as_tensor(X, dtype=torch.float32, device=device))
    return logits.softmax(dim=1).cpu().numpy()


def compute_metrics(y: np.ndarray, proba: np.ndarray) -> dict[str, float]:
    n_classes = proba.shape[1]
    pred = proba.argmax(axis=1)
    return {
        "top1": accuracy_score(y, pred),
        "top5": top_k_accuracy_score(y, proba, k=min(5, n_classes), labels=range(n_classes)),
        "macro_f1": f1_score(y, pred, average="macro", labels=range(n_classes), zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
    }


def train_probe(
    data: ProbeData, cfg: ProbeConfig, device: torch.device, log_epoch=None
) -> tuple[LinearProbe, int]:
    """Train with AdamW + cosine schedule
    keep the epoch with the best validation macro-F1
    """
    torch.manual_seed(cfg.seed)
    X_train = torch.as_tensor(data.X["train"], dtype=torch.float32, device=device)
    y_train = torch.as_tensor(data.y["train"], device=device)
    std = data.X["train"].std(axis=0) + 1e-6
    model = LinearProbe(data.X["train"].mean(axis=0), std, len(data.classes)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    generator = torch.Generator(device="cpu").manual_seed(cfg.seed)

    best_f1, best_epoch, best_state = -1.0, 0, None
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        order = torch.randperm(len(X_train), generator=generator).to(device)
        total = 0.0
        for start in range(0, len(order), cfg.batch_size):
            batch = order[start : start + cfg.batch_size]
            loss = F.cross_entropy(model(X_train[batch]), y_train[batch])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        scheduler.step()

        proba = predict_proba(model, data.X["val"], device)
        val = compute_metrics(data.y["val"], proba)
        if log_epoch is not None:
            log_epoch(
                epoch, {"train_loss": total / len(order), **{f"val_{k}": v for k, v in val.items()}}
            )
        if val["macro_f1"] > best_f1:
            best_f1, best_epoch, best_state = (
                val["macro_f1"],
                epoch,
                copy.deepcopy(model.state_dict()),
            )

    model.load_state_dict(best_state)
    return model, best_epoch


def confusion_figure(y: np.ndarray, pred: np.ndarray, classes: list[str]) -> Figure:
    """Row-normalised confusion matrix"""
    matrix = confusion_matrix(y, pred, labels=range(len(classes)), normalize="true")
    size = max(6, len(classes) * 0.35)
    fig = Figure(figsize=(size + 2, size))  # no pyplot: nothing opens a window
    ax = fig.subplots()
    image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=90, fontsize=7)
    ax.set_yticks(range(len(classes)), classes, fontsize=7)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    fig.colorbar(image, ax=ax, fraction=0.04, label="Share of the true class")
    fig.tight_layout()
    return fig


def run_probe(
    cfg: BaselinesConfig, backbone: str, task: ProbeTask, device: str | None = None
) -> dict[str, object]:
    """Train and evaluate one probe, log everything to MLflow and return the test metrics"""
    features, ids, meta = load_features(features_path(cfg.paths.features_dir, backbone))
    manifest = pd.read_csv(cfg.paths.manifest, keep_default_na=False)
    data = prepare_data(manifest, features, ids, task)
    target = pick_device(device)

    mlflow.set_tracking_uri(cfg.tracking.tracking_uri)
    mlflow.set_experiment(cfg.tracking.experiment)
    with mlflow.start_run(run_name=f"{backbone} | {task.task} | {task.protocol}"):
        mlflow.set_tags(
            {
                "stage": "linear-probe",
                "manifest_sha256": file_sha256(cfg.paths.manifest),
                "features_manifest_sha256": meta.get("manifest_sha256", ""),
            }
        )
        mlflow.log_params(
            {
                "backbone": backbone,
                "timm_name": meta.get("timm_name"),
                "image_size": meta.get("image_size"),
                "task": task.task,
                "protocol": task.protocol,
                "n_classes": len(data.classes),
                **{f"n_{split}": len(data.y[split]) for split in SPLITS},
                **asdict(cfg.probe),
            }
        )

        def log_epoch(epoch: int, metrics: dict[str, float]) -> None:
            mlflow.log_metrics(metrics, step=epoch)

        model, best_epoch = train_probe(data, cfg.probe, target, log_epoch)
        results: dict[str, float] = {"best_epoch": best_epoch}
        for split in ("val", "test"):
            proba = predict_proba(model, data.X[split], target)
            metrics = compute_metrics(data.y[split], proba)
            results.update({f"{split}_{k}": v for k, v in metrics.items()})
        if len(data.y_multi):
            pred = predict_proba(model, data.X_multi, target).argmax(axis=1)
            hits = [p in labels for p, labels in zip(pred, data.y_multi, strict=True)]
            results["test_multi_style_any_match"] = float(np.mean(hits))
        mlflow.log_metrics(results)

        test_pred = predict_proba(model, data.X["test"], target).argmax(axis=1)
        report = classification_report(
            data.y["test"],
            test_pred,
            labels=range(len(data.classes)),
            target_names=data.classes,
            output_dict=True,
            zero_division=0,
        )
        mlflow.log_text(pd.DataFrame(report).T.to_csv(), "per_class_test.csv")
        if len(data.classes) <= 60:  # a 726 x 726 matrix would be unreadable
            figure = confusion_figure(data.y["test"], test_pred, data.classes)
            mlflow.log_figure(figure, "confusion_matrix_test.png")

    return {"backbone": backbone, "task": task.task, "protocol": task.protocol, **results}


def results_table(results: list[dict[str, object]]) -> pd.DataFrame:
    columns = ["backbone", "task", "protocol", "test_top1", "test_top5", "test_macro_f1"]
    table = pd.DataFrame(results)[columns]
    return table.sort_values(["task", "protocol", "test_macro_f1"], ascending=[True, True, False])
