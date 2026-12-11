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
