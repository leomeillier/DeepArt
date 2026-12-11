"""audit every file of the raw dataset, without modifying anything"""

from __future__ import annotations

import hashlib
import io
import multiprocessing
import re
import unicodedata
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
METADATA_FILES = {"classes.csv", "wclasses.csv"}
NOT_AN_IMAGE = "not_an_image"
_GRAYSCALE_MODES = {"1", "L", "LA", "I", "I;16", "F"}
_GRAYSCALE_MAX_CHANNEL_SPREAD = 2.0
_OBJECT_ADDRESS = re.compile(r" ?<[^<>]* at 0x[0-9a-fA-F]+>")

AUDIT_COLUMNS = [
    "path",
    "style_dir",
    "file_name",
    "size_bytes",
    "sha256",
    "readable",
    "error",
    "format",
    "mode",
    "width",
    "height",
    "is_grayscale",
    "pixel_std",
    "phash",
]


def discover_files(raw_dir: Path) -> tuple[list[Path], list[str]]:
    """List the files of every style folder, and anything that does not fit the layout

    Expected layout: raw_dir/<style>/<artist>_<title>.<ext>, plus the Kaggle metadata
    """
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: '{raw_dir}'")

    files: list[Path] = []
    unexpected: list[str] = []
    for entry in sorted(raw_dir.iterdir()):
        if not entry.is_dir():
            if entry.name not in METADATA_FILES:
                unexpected.append(entry.name)
            continue
        for path in sorted(entry.iterdir()):
            if path.is_file():
                files.append(path)
            else:
                unexpected.append(path.relative_to(raw_dir).as_posix() + "/")

    if not files:
        raise ValueError(f"No files found in the style folders of '{raw_dir}'")
    return files, unexpected


def inspect_file(raw_dir: str, relative_path: str) -> dict[str, object]:
    """Inspect one file"""
    path = Path(raw_dir) / relative_path
    style_dir, file_name = relative_path.split("/", 1)
    record: dict[str, object] = dict.fromkeys(AUDIT_COLUMNS, None)
    record.update(
        path=relative_path,
        style_dir=style_dir,
        file_name=file_name,
        readable=False,
        error="",
        is_grayscale=False,
    )

    try:
        data = path.read_bytes()
    except OSError as error:
        record["error"] = _describe(error)
        return record

    record["size_bytes"] = len(data)
    record["sha256"] = hashlib.sha256(data).hexdigest()
    if path.suffix.lower() not in IMAGE_EXTENSIONS:
        record["error"] = NOT_AN_IMAGE
        return record

    try:
        with Image.open(io.BytesIO(data)) as image:
            image.verify()
        with Image.open(io.BytesIO(data)) as image:
            record.update(format=image.format, mode=image.mode)
            record.update(width=image.width, height=image.height)
            image.load()
            record["phash"] = str(imagehash.phash(image))
            thumbnail = image.convert("RGB")
            thumbnail.thumbnail((256, 256))

        pixels = np.asarray(thumbnail, dtype=np.float32)
        channel_spread = float(
            np.abs(pixels[..., 0] - pixels[..., 1]).mean()
            + np.abs(pixels[..., 1] - pixels[..., 2]).mean()
        )
        record["pixel_std"] = round(float(pixels.std()), 3)
        record["is_grayscale"] = (
            record["mode"] in _GRAYSCALE_MODES or channel_spread < _GRAYSCALE_MAX_CHANNEL_SPREAD
        )
        record["readable"] = True
    except Exception as error:
        record["error"] = _describe(error)
        record["phash"] = None
    return record


def _describe(error: Exception) -> str:
    """Short, reproducible error message (memory addresses removed)"""
    return _OBJECT_ADDRESS.sub("", f"{type(error).__name__}: {error}")[:300]


def run_audit(
    raw_dir: Path,
    workers: int | None = None,
    limit: int | None = None,
    progress: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    """Audit the dataset in parallel and return the per-file table and unexpected entries"""
    files, unexpected = discover_files(raw_dir)
    if limit is not None and limit < len(files):
        files = files[:: max(1, len(files) // limit)][:limit]

    relative_paths = [path.relative_to(raw_dir).as_posix() for path in files]
    inspect = partial(inspect_file, str(raw_dir))
    bar = partial(tqdm, total=len(relative_paths), desc="Auditing", disable=not progress)

    if workers == 1:
        records = [inspect(path) for path in bar(relative_paths)]
    else:
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=context) as executor:
            records = list(bar(executor.map(inspect, relative_paths, chunksize=32)))
    return pd.DataFrame.from_records(records, columns=AUDIT_COLUMNS), unexpected


def save_audit(table: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, encoding="utf-8")


def load_audit(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"'{path}' not found: run 'deepart data audit' first")
    text_columns = ["path", "style_dir", "file_name", "sha256", "error", "format", "mode", "phash"]
    table = pd.read_csv(
        path,
        encoding="utf-8",
        dtype=dict.fromkeys(text_columns, "string"),
        keep_default_na=False,
        na_values={"width": [""], "height": [""], "pixel_std": [""], "size_bytes": [""]},
    )
    table["readable"] = table["readable"].astype(str).str.lower() == "true"
    table["is_grayscale"] = table["is_grayscale"].astype(str).str.lower() == "true"
    return table


# cross-check with the Kaggle metadata


@dataclass
class KaggleCheck:
    rows: int
    missing_on_disk: list[str] = field(default_factory=list)
    not_listed: int = 0
    phash_identical: int = 0
    phash_close: int = 0
    phash_different: list[str] = field(default_factory=list)


_MOJIBAKE = re.compile(r"([ãâåäÃÂÅÄ])([\x80-\xbf])")
_LEAD_BYTES = {"ã": "Ã", "â": "Â", "å": "Å", "ä": "Ä"}


def repair_mojibake(text: str) -> str:
    """Repair UTF-8 decoded as Latin-1 then lower-cased: 'eugã¨ne-grasset' -> 'eugène-grasset'."""

    def _fix(match: re.Match[str]) -> str:
        raw = _LEAD_BYTES.get(match.group(1), match.group(1)) + match.group(2)
        for encoding in ("latin-1", "cp1252"):
            try:
                return raw.encode(encoding).decode("utf-8")
            except (UnicodeEncodeError, UnicodeDecodeError):
                continue
        return match.group(0)

    return _MOJIBAKE.sub(_fix, text)


def _path_key(path: str) -> str:
    """Comparable path: classes.csv may hold broken names that the disk has repaired."""
    return unicodedata.normalize("NFC", repair_mojibake(path.replace("\\", "/")))


def check_against_kaggle(audit: pd.DataFrame, classes_csv: Path) -> KaggleCheck | None:
    """Compare the audit with 'classes.csv'"""
    if not classes_csv.exists():
        return None
    meta = pd.read_csv(classes_csv, dtype=str, keep_default_na=False, encoding="utf-8")
    if not {"filename", "phash"} <= set(meta.columns):
        raise ValueError(f"'{classes_csv}' has no 'filename' and 'phash' columns")

    listed = dict(zip(meta["filename"].map(_path_key), meta["phash"].str.lower(), strict=True))
    images = audit[audit["readable"]]
    on_disk = dict(zip(images["path"].map(_path_key), images["phash"], strict=True))
    all_files = set(audit["path"].map(_path_key))

    check = KaggleCheck(rows=len(meta))
    check.missing_on_disk = sorted(path for path in listed if path not in all_files)
    check.not_listed = sum(path not in listed for path in on_disk)
    for path, expected in listed.items():
        actual = on_disk.get(path)
        if actual is None or len(expected) != 16:
            continue
        distance = imagehash.hex_to_hash(actual) - imagehash.hex_to_hash(expected)
        if distance == 0:
            check.phash_identical += 1
        elif distance <= 4:
            check.phash_close += 1
        else:
            check.phash_different.append(path)
    return check


def report_header(title: str) -> list[str]:
    stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    return [f"# {title}", "", f"_Generated by the DeepArt data pipeline on {stamp}._", ""]


def markdown(table: pd.DataFrame) -> str:
    return table.to_markdown(index=False, intfmt=",", floatfmt=",.1f")


def audit_report(
    audit: pd.DataFrame, unexpected: Sequence[str], kaggle: KaggleCheck | None = None
) -> str:
    images = audit[audit["error"] != NOT_AN_IMAGE]
    readable = images[images["readable"]]
    unreadable = images[~images["readable"]]
    others = audit[audit["error"] == NOT_AN_IMAGE]
    smaller_side = np.minimum(readable["width"], readable["height"])

    overview = [
        ("Files in style folders", len(audit)),
        ("Style folders", audit["style_dir"].nunique()),
        ("Readable images", len(readable)),
        ("Unreadable images (corrupt / truncated)", len(unreadable)),
        ("Non-image files", len(others)),
        ("Unexpected entries (root files, nested folders)", len(unexpected)),
        ("Grayscale images", int(readable["is_grayscale"].sum())),
        ("Near-uniform images (pixel std < 4)", int((readable["pixel_std"] < 4).sum())),
    ]
    lines = report_header("Dataset audit")
    lines += ["## Overview", "", markdown(pd.DataFrame(overview, columns=["Check", "Files"])), ""]

    if kaggle is not None:
        rows = [
            ("Rows in classes.csv", kaggle.rows),
            ("Listed but missing on disk", len(kaggle.missing_on_disk)),
            ("Images on disk not listed", kaggle.not_listed),
            ("Perceptual hash identical", kaggle.phash_identical),
            ("Perceptual hash 1-4 bits apart", kaggle.phash_close),
            ("Perceptual hash different (> 4 bits)", len(kaggle.phash_different)),
        ]
        lines += ["## Comparison with the Kaggle metadata (classes.csv)", ""]
        lines += [markdown(pd.DataFrame(rows, columns=["Check", "Files"])), ""]
        lines += [
            "classes.csv lists each artwork once, so copies of an artwork filed under a second",
            "style are expected among the images not listed. Files missing on disk point to an",
            "incomplete download or extraction; different hashes to files that changed.",
            "",
        ]
        examples = [f"- missing: `{path}`" for path in kaggle.missing_on_disk[:20]]
        examples += [f"- different hash: `{path}`" for path in kaggle.phash_different[:20]]
        lines += examples + ([""] if examples else [])

    if len(unreadable):
        lines += ["## Unreadable images", "", markdown(unreadable[["path", "error"]].head(30))]
        lines += [""]
    if len(others) or unexpected:
        lines += ["## Non-image files and unexpected entries", ""]
        lines += [f"- `{path}`" for path in list(others["path"].head(30)) + list(unexpected)[:30]]
        lines += [""]

    formats = readable.groupby(["format", "mode"]).size().rename("Images").reset_index()
    formats = formats.sort_values("Images", ascending=False)
    lines += ["## Formats and colour modes", "", markdown(formats), ""]

    sizes = pd.DataFrame(
        {"Width": readable["width"], "Height": readable["height"], "Smaller side": smaller_side}
    )
    describe = sizes.describe(percentiles=[0.01, 0.5, 0.99]).drop(index="count").round(0)
    describe = describe.astype(int).rename_axis("Statistic").reset_index()
    thresholds = pd.DataFrame(
        [(f"< {t} px", int((smaller_side < t).sum())) for t in (64, 128, 224, 256, 512)],
        columns=["Smaller side", "Images"],
    )
    lines += ["## Dimensions", "", markdown(describe), "", markdown(thresholds), ""]

    gray = readable.groupby("style_dir")["is_grayscale"].agg(["sum", "mean"])
    gray = gray.sort_values("mean", ascending=False).head(10).reset_index()
    gray.columns = ["Style", "Grayscale", "Share"]
    gray["Share"] = gray["Share"].map("{:.1%}".format)
    lines += ["## Grayscale images per style", "", markdown(gray), ""]
    lines += [
        "A style with many grayscale images (engravings, drawings) offers the model a shortcut:",
        "colour alone would then predict the style. Worth keeping in mind during evaluation",
        "",
    ]

    copies = readable[readable.groupby("sha256")["path"].transform("size") > 1]
    same_name = copies.groupby("sha256")["file_name"].nunique() == 1
    duplicates = pd.DataFrame(
        [
            (
                "Same file name in several style folders",
                int(same_name.sum()),
                int(copies["sha256"].isin(same_name[same_name].index).sum()),
            ),
            (
                "Same image under different names",
                int((~same_name).sum()),
                int(copies["sha256"].isin(same_name[~same_name].index).sum()),
            ),
        ],
        columns=["Kind", "Groups", "Files"],
    )
    lines += ["## Exact duplicates (identical bytes)", "", markdown(duplicates), ""]

    bad_names = int((~readable["file_name"].str.contains("_", regex=False)).sum())
    lines += ["## File names", "", f"- Names not matching `<artist>_<title>`: {bad_names}", ""]
    return "\n".join(lines)
