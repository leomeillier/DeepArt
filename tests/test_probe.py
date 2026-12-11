import json

import numpy as np
import pandas as pd
import pytest
import yaml

pytest.importorskip("torch")
pytest.importorskip("mlflow")

import mlflow
from typer.testing import CliRunner

from deepart.cli import app
from deepart.config import ProbeConfig, ProbeTask, load_baselines_config
from deepart.features import pick_device
from deepart.probe import compute_metrics, predict_proba, prepare_data, train_probe

STYLES = ["Baroque", "Cubism", "Impressionism", "Rococo"]


def synthetic(n_artists=40, per_artist=30, dim=16, seed=0):
    """Manifest and embeddings where each style and artist shifts the embedding"""
    rng = np.random.default_rng(seed)
    style_centres = rng.normal(0, 3, (len(STYLES), dim))
    rows, features = [], []
    for a in range(n_artists):
        style = a % len(STYLES)
        artist_shift = rng.normal(0, 1, dim)
        for w in range(per_artist):
            split = ["train"] * 7 + ["val", "val"] + ["test"]
            unseen = "train" if a < n_artists * 0.7 else ("val" if a < n_artists * 0.85 else "test")
            styles = STYLES[style]
            if w == 9 and a % 5 == 0:  # some test artworks filed under two styles
                styles = "|".join(sorted({STYLES[style], STYLES[(style + 1) % len(STYLES)]}))
            rows.append(
                {
                    "artwork_id": f"artist-{a}_work-{w}",
                    "artist": f"artist-{a}",
                    "styles": styles,
                    "n_styles": styles.count("|") + 1,
                    "artist_eligible": a != 0,
                    "split": split[w % 10],
                    "split_unseen_artists": "excluded" if w == 1 and a == 3 else unseen,
                }
            )
            features.append(style_centres[style] + artist_shift + rng.normal(0, 0.5, dim))
    manifest = pd.DataFrame(rows)
    ids = manifest["artwork_id"].to_numpy(dtype=str)
    return manifest, np.asarray(features, dtype=np.float32), ids


def test_style_task_keeps_multi_style_artworks_for_a_separate_score():
    manifest, features, ids = synthetic()
    data = prepare_data(manifest, features, ids, ProbeTask("style", "split"))
    multi_test = ((manifest["n_styles"] > 1) & (manifest["split"] == "test")).sum()
    single = manifest[manifest["n_styles"] == 1]

    assert data.classes == STYLES
    assert len(data.y["train"]) == (single["split"] == "train").sum()
    assert len(data.y_multi) == multi_test
    assert all(len(labels) == 2 for labels in data.y_multi)


def test_artist_task_uses_eligible_artists_only():
    manifest, features, ids = synthetic()
    data = prepare_data(manifest, features, ids, ProbeTask("artist", "split"))
    assert "artist-0" not in data.classes
    assert len(data.classes) == manifest["artist"].nunique() - 1


def test_excluded_artworks_are_left_out():
    manifest, features, ids = synthetic()
    data = prepare_data(manifest, features, ids, ProbeTask("style", "split_unseen_artists"))
    kept = manifest[(manifest["split_unseen_artists"] != "excluded") & (manifest["n_styles"] == 1)]
    assert sum(len(y) for y in data.y.values()) == len(kept)


def test_missing_embeddings_are_reported():
    manifest, features, ids = synthetic()
    with pytest.raises(ValueError, match="no embedding"):
        prepare_data(manifest, features[:-1], ids[:-1], ProbeTask("style", "split"))


def test_artist_task_requires_seen_artists():
    with pytest.raises(ValueError):
        ProbeTask("artist", "split_unseen_artists")


def test_probe_learns_a_separable_task():
    manifest, features, ids = synthetic()
    data = prepare_data(manifest, features, ids, ProbeTask("style", "split"))
    device = pick_device("cpu")
    model, best_epoch = train_probe(data, ProbeConfig(epochs=20, batch_size=64, lr=1e-2), device)
    metrics = compute_metrics(data.y["test"], predict_proba(model, data.X["test"], device))
    assert metrics["top1"] > 0.9
    assert 1 <= best_epoch <= 20


def test_probe_command_logs_runs_to_mlflow(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    manifest, features, ids = synthetic()
    manifest.to_csv("manifest.csv", index=False)
    (tmp_path / "features").mkdir()
    meta = json.dumps({"timm_name": "synthetic", "image_size": 0, "manifest_sha256": "x"})
    np.savez("features/synthetic.npz", features=features, artwork_id=ids, meta=meta)
    config = {
        "paths": {
            "manifest": "manifest.csv",
            "features_dir": "features",
            "reports_dir": "reports",
        },
        "backbones": {"synthetic": {"timm_name": "none"}},
        "probe": {"epochs": 3, "batch_size": 256},
        "tasks": [
            {"task": "style", "protocol": "split"},
            {"task": "style", "protocol": "split_unseen_artists"},
            {"task": "artist", "protocol": "split"},
        ],
        "tracking": {"tracking_uri": f"sqlite:///{tmp_path / 'mlflow.db'}", "experiment": "test"},
    }
    (tmp_path / "baselines.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")

    result = CliRunner().invoke(app, ["probe", "run", "-c", "baselines.yaml", "--device", "cpu"])
    assert result.exit_code == 0, result.output

    cfg = load_baselines_config(tmp_path / "baselines.yaml")
    mlflow.set_tracking_uri(cfg.tracking.tracking_uri)
    runs = mlflow.search_runs(experiment_names=["test"])
    assert len(runs) == 3
    assert runs["metrics.test_macro_f1"].notna().all()
    style_run = runs[runs["params.protocol"] == "split"].query("`params.task` == 'style'")
    assert style_run["metrics.test_multi_style_any_match"].notna().all()
    artifacts = mlflow.MlflowClient().list_artifacts(style_run["run_id"].iloc[0])
    assert {"confusion_matrix_test.png", "per_class_test.csv"} <= {a.path for a in artifacts}
    assert "synthetic" in (tmp_path / "reports" / "linear_probes.md").read_text(encoding="utf-8")
