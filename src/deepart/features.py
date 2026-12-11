"""embed every artwork with frozen pretrained backbones (timm)"""

from __future__ import annotations

import hashlib
import json
import math
from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from deepart.config import BackboneConfig


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def pick_device(device: str | None = None) -> torch.device:
    if device:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ArtworkImages(Dataset):
    """Images decoded at reduced size"""

    def __init__(self, paths: list[Path], transform, decode_size: int) -> None:
        self.paths = paths
        self.transform = transform
        self.decode_size = decode_size

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        with Image.open(self.paths[index]) as image:
            image.draft("RGB", (self.decode_size, self.decode_size))  # no-op for non-JPEG
            return self.transform(image.convert("RGB"))


def load_backbone(
    backbone: BackboneConfig, pretrained: bool = True
) -> tuple[torch.nn.Module, object, int]:
    """Return the frozen model (pooled embedding output), its eval transform and decode size"""
    model = timm.create_model(
        backbone.timm_name, pretrained=pretrained, num_classes=0, img_size=backbone.image_size
    )
    data_config = timm.data.resolve_model_data_config(model)
    data_config["input_size"] = (3, backbone.image_size, backbone.image_size)
    transform = timm.data.create_transform(**data_config, is_training=False)
    decode_size = math.ceil(backbone.image_size / data_config["crop_pct"])
    return model.eval().requires_grad_(False), transform, decode_size


def features_path(features_dir: Path, name: str) -> Path:
    return Path(features_dir) / f"{name}.npz"


def extract_features(
    name: str,
    backbone: BackboneConfig,
    manifest_path: Path,
    raw_dir: Path,
    features_dir: Path,
    batch_size: int = 64,
    workers: int = 4,
    device: str | None = None,
    limit: int | None = None,
    force: bool = False,
    pretrained: bool = True,
    progress: bool = True,
) -> Path:
    """Embed the artworks of the manifest and save <features_dir>/<name>.npz"""
    manifest = pd.read_csv(manifest_path, keep_default_na=False)
    if limit is not None and limit < len(manifest):
        manifest = manifest.iloc[:: max(1, len(manifest) // limit)].head(limit)
    ids = manifest["artwork_id"].to_numpy(dtype=str)
    out = features_path(features_dir, name)
    settings = {"timm_name": backbone.timm_name, "image_size": backbone.image_size}

    if out.exists() and not force:
        _, cached_ids, meta = load_features(out)
        same_settings = all(meta.get(key) == value for key, value in settings.items())
        if same_settings and set(ids) <= set(cached_ids):
            return out

    model, transform, decode_size = load_backbone(backbone, pretrained=pretrained)
    target = pick_device(device)
    model.to(target)
    dataset = ArtworkImages([Path(raw_dir) / p for p in manifest["path"]], transform, decode_size)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=workers,
        pin_memory=target.type == "cuda",
        multiprocessing_context="spawn" if workers > 0 else None,
    )
    if target.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        autocast = torch.autocast("cuda", dtype=dtype)
    else:
        autocast = nullcontext()

    chunks = []
    with torch.inference_mode(), autocast:
        for images in tqdm(loader, desc=f"Embedding ({name})", disable=not progress):
            embeddings = model(images.to(target, non_blocking=True))
            chunks.append(embeddings.float().cpu().numpy().astype(np.float16))

    meta = {
        **settings,
        "backbone": name,
        "manifest_sha256": file_sha256(manifest_path),
        "device": str(target),
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, features=np.concatenate(chunks), artwork_id=ids, meta=json.dumps(meta))
    return out


def load_features(path: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    """Return (features float32, artwork ids, metadata) of a cached embedding file"""
    with np.load(path, allow_pickle=False) as data:
        features = data["features"].astype(np.float32)
        ids = data["artwork_id"].astype(str)
        meta = json.loads(str(data["meta"]))
    return features, ids, meta
