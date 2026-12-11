from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass
class PathsConfig:
    raw_dir: Path = Path("data/raw/wikiart")
    interim_dir: Path = Path("data/interim")
    metadata_dir: Path = Path("data/metadata")
    reports_dir: Path = Path("reports/data")

    def __post_init__(self) -> None:
        for f in fields(self):
            setattr(self, f.name, Path(getattr(self, f.name)))

    @property
    def audit_table(self) -> Path:
        return self.interim_dir / "audit.csv"


@dataclass
class AuditConfig:
    workers: int | None = None


@dataclass
class CleaningConfig:
    min_side: int = 128
    near_duplicate_max_distance: int = 4
    near_duplicate_max_aspect_diff: float = 0.02
    min_pixel_std: float = 4.0
    drop_near_duplicates: bool = False
    suspicious_group_size: int = 10


@dataclass
class SplitConfig:
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    seed: int = 42
    min_artist_images: int = 20

    def __post_init__(self) -> None:
        if self.val_ratio < 0 or self.test_ratio < 0 or self.val_ratio + self.test_ratio >= 1:
            raise ValueError("val_ratio and test_ratio must be >= 0 and sum to < 1")

    @property
    def ratios(self) -> dict[str, float]:
        train = 1 - self.val_ratio - self.test_ratio
        return {"train": train, "val": self.val_ratio, "test": self.test_ratio}


@dataclass
class DataConfig:
    paths: PathsConfig = field(default_factory=PathsConfig)
    audit: AuditConfig = field(default_factory=AuditConfig)
    cleaning: CleaningConfig = field(default_factory=CleaningConfig)
    split: SplitConfig = field(default_factory=SplitConfig)


def _section(cls: type, values: dict[str, Any] | None) -> Any:
    values = values or {}
    known = {f.name for f in fields(cls)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"Unknown keys for {cls.__name__}: {sorted(unknown)}")
    return cls(**values)


def load_data_config(path: Path | None) -> DataConfig:
    """Load configs/data.yaml"""
    if path is None:
        return DataConfig()
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return DataConfig(
        paths=_section(PathsConfig, raw.get("paths")),
        audit=_section(AuditConfig, raw.get("audit")),
        cleaning=_section(CleaningConfig, raw.get("cleaning")),
        split=_section(SplitConfig, raw.get("split")),
    )


# Baselines: frozen embeddings + linear probes (configs/baselines.yaml)


@dataclass
class BaselinePaths:
    manifest: Path = Path("data/metadata/manifest.csv")
    raw_dir: Path = Path("data/raw/wikiart")
    features_dir: Path = Path("data/features")
    reports_dir: Path = Path("reports/baselines")

    def __post_init__(self) -> None:
        for f in fields(self):
            setattr(self, f.name, Path(getattr(self, f.name)))


@dataclass
class BackboneConfig:
    timm_name: str
    image_size: int = 224


@dataclass
class ExtractionConfig:
    batch_size: int = 64
    workers: int = 4


@dataclass
class ProbeConfig:
    epochs: int = 50
    batch_size: int = 1024
    lr: float = 1e-3
    weight_decay: float = 1e-4
    seed: int = 42


@dataclass
class ProbeTask:
    task: str  # "style" or "artist"
    protocol: str  # "split" or "split_unseen_artists"

    def __post_init__(self) -> None:
        if self.task not in {"style", "artist"}:
            raise ValueError(f"Unknown task '{self.task}'")
        if self.protocol not in {"split", "split_unseen_artists"}:
            raise ValueError(f"Unknown protocol '{self.protocol}'")
        if self.task == "artist" and self.protocol != "split":
            raise ValueError("The artist task needs the seen-artists protocol ('split')")


@dataclass
class TrackingConfig:
    tracking_uri: str = "sqlite:///mlflow.db"
    experiment: str = "baselines-linear-probe"


@dataclass
class BaselinesConfig:
    paths: BaselinePaths = field(default_factory=BaselinePaths)
    backbones: dict[str, BackboneConfig] = field(default_factory=dict)
    extraction: ExtractionConfig = field(default_factory=ExtractionConfig)
    probe: ProbeConfig = field(default_factory=ProbeConfig)
    tasks: list[ProbeTask] = field(default_factory=list)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)


def load_baselines_config(path: Path) -> BaselinesConfig:
    """Load configs/baselines.yaml"""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return BaselinesConfig(
        paths=_section(BaselinePaths, raw.get("paths")),
        backbones={
            name: _section(BackboneConfig, values)
            for name, values in (raw.get("backbones") or {}).items()
        },
        extraction=_section(ExtractionConfig, raw.get("extraction")),
        probe=_section(ProbeConfig, raw.get("probe")),
        tasks=[_section(ProbeTask, values) for values in raw.get("tasks") or []],
        tracking=_section(TrackingConfig, raw.get("tracking")),
    )
