import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")

from deepart.config import BackboneConfig, CleaningConfig, SplitConfig  # noqa: E402
from deepart.data.audit import run_audit  # noqa: E402
from deepart.data.clean import clean_audit  # noqa: E402
from deepart.data.split import build_manifest  # noqa: E402
from deepart.features import extract_features, load_features  # noqa: E402

TINY = BackboneConfig(timm_name="vit_tiny_patch16_224", image_size=32)


@pytest.fixture
def manifest_file(raw_dataset, tmp_path):
    table, _ = run_audit(raw_dataset, workers=1, progress=False)
    artworks = clean_audit(table, CleaningConfig()).artworks
    path = tmp_path / "manifest.csv"
    build_manifest(artworks, SplitConfig(min_artist_images=2)).to_csv(path, index=False)
    return path


def extract(manifest_file, raw_dataset, tmp_path, **kwargs):
    options = {"workers": 0, "pretrained": False, "progress": False, "device": "cpu"}
    return extract_features(
        "tiny", TINY, manifest_file, raw_dataset, tmp_path / "features", **{**options, **kwargs}
    )


def test_embeddings_follow_the_manifest(manifest_file, raw_dataset, tmp_path):
    path = extract(manifest_file, raw_dataset, tmp_path)
    features, ids, meta = load_features(path)
    manifest = pd.read_csv(manifest_file, keep_default_na=False)

    assert features.shape == (len(manifest), 192)  # vit_tiny embedding width
    assert ids.tolist() == manifest["artwork_id"].tolist()
    assert np.isfinite(features).all()
    assert meta["timm_name"] == TINY.timm_name and meta["image_size"] == 32


def test_cached_embeddings_are_reused(manifest_file, raw_dataset, tmp_path):
    path = extract(manifest_file, raw_dataset, tmp_path)
    modified = path.stat().st_mtime_ns
    assert extract(manifest_file, raw_dataset, tmp_path) == path
    assert path.stat().st_mtime_ns == modified
    extract(manifest_file, raw_dataset, tmp_path, force=True)
    assert path.stat().st_mtime_ns != modified


def test_parallel_loading_matches_sequential(manifest_file, raw_dataset, tmp_path):
    torch.manual_seed(0)  # same random weights for both runs
    sequential, _, _ = load_features(extract(manifest_file, raw_dataset, tmp_path / "a"))
    torch.manual_seed(0)
    parallel_path = extract(manifest_file, raw_dataset, tmp_path / "b", workers=2)
    parallel, _, _ = load_features(parallel_path)
    np.testing.assert_allclose(sequential, parallel, atol=1e-2)


def test_limit_embeds_a_sample(manifest_file, raw_dataset, tmp_path):
    features, _, _ = load_features(extract(manifest_file, raw_dataset, tmp_path, limit=5))
    assert len(features) == 5
