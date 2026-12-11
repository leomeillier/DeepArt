"""turn the audit table into one row per unique artwork, logging every excluded file.

Rules:

1. ``not_an_image``     the file does not have an image extension (Thumbs.db, notes...)
2. ``unreadable``       the image cannot be fully decoded (corrupt or truncated)
3. ``bad_filename``     the name does not follow ``<artist>_<title>``
4. ``too_small``        the smaller side is below ``cleaning.min_side`` pixels
5. ``merged_copy``      same artwork (artist + title) stored in several style folders: one row
                        is kept and its ``styles`` column lists every style
6. ``exact_duplicate``  byte-identical image stored under another name: one row is kept and the
                        other artist names, if any, go to ``other_artists``
7. ``near_duplicate``   only if ``cleaning.drop_near_duplicates`` is true. By default near
                        duplicates are kept and share a ``group_id`` so that splits never
                        separate them.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Hashable, Iterable
from dataclasses import dataclass
from pathlib import PurePath, PurePosixPath
import numpy as np
import pandas as pd
from deepart.config import CleaningConfig
from deepart.data.audit import NOT_AN_IMAGE

UNREADABLE = "unreadable"
BAD_FILENAME = "bad_filename"
TOO_SMALL = "too_small"
MERGED_COPY = "merged_copy"
EXACT_DUPLICATE = "exact_duplicate"
NEAR_DUPLICATE = "near_duplicate"
REASONS = (
    NOT_AN_IMAGE,
    UNREADABLE,
    BAD_FILENAME,
    TOO_SMALL,
    MERGED_COPY,
    EXACT_DUPLICATE,
    NEAR_DUPLICATE,
)

SEPARATOR = "|"  
ARTWORK_COLUMNS = [
    "artwork_id",
    "path",
    "artist",
    "artist_raw",
    "title",
    "styles",
    "n_styles",
    "width",
    "height",
    "is_grayscale",
    "group_id",
    "group_size",
    "other_artists",
]
LOG_COLUMNS = ["path", "reason", "detail", "kept_path"]

_MOJIBAKE = re.compile(r"([ãâåäÃÂÅÄ])([\x80-\xbf])")
_LEAD_BYTES = {"ã": "Ã", "â": "Â", "å": "Å", "ä": "Ä"}


def repair_mojibake(text: str) -> str:
    def _fix(match: re.Match[str]) -> str:
        raw = _LEAD_BYTES.get(match.group(1), match.group(1)) + match.group(2)
        for encoding in ("latin-1", "cp1252"):
            try:
                return raw.encode(encoding).decode("utf-8")
            except (UnicodeEncodeError, UnicodeDecodeError):
                continue
        return match.group(0)
    return _MOJIBAKE.sub(_fix, text)


def to_ascii_slug(text: str) -> str:
    """Repair, strip accents and stray whitespace"""
    repaired = repair_mojibake(text)
    folded = unicodedata.normalize("NFKD", repaired).encode("ascii", "ignore").decode("ascii")
    return folded.strip().strip("-")


def parse_filename(path: PurePath) -> tuple[str, str]:
    """Return the raw ``(artist, title)`` slugs of a WikiArt file name    """
    try:
        artist, title = path.stem.split("_", 1)
    except ValueError as error:
        raise ValueError(f"Expected '<artist>_<title>{path.suffix}', got '{path.name}'") from error
    if not artist.strip() or not title.strip():
        raise ValueError(f"Artist or title is empty in '{path.name}'")
    return artist, title


def _parse(file_name: str) -> tuple[str, str] | None:
    try:
        return parse_filename(PurePosixPath(file_name))
    except ValueError:
        return None


class UnionFind:
    def __init__(self, items: Iterable[Hashable] = ()) -> None:
        self._parent: dict[Hashable, Hashable] = {}
        self._size: dict[Hashable, int] = {}
        for item in items:
            self.add(item)

    def add(self, item: Hashable) -> None:
        if item not in self._parent:
            self._parent[item] = item
            self._size[item] = 1

    def find(self, item: Hashable) -> Hashable:
        self.add(item)
        root = item
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[item] != root:  
            self._parent[item], item = root, self._parent[item]
        return root

    def union(self, a: Hashable, b: Hashable) -> None:
        root_a, root_b = self.find(a), self.find(b)
        if root_a == root_b:
            return
        if self._size[root_a] < self._size[root_b]:
            root_a, root_b = root_b, root_a
        self._parent[root_b] = root_a
        self._size[root_a] += self._size[root_b]


def near_duplicate_pairs(
    hashes: np.ndarray, max_distance: int, block_size: int = 128
) -> np.ndarray:
    hashes = np.asarray(hashes, dtype=np.uint64)
    pairs: list[np.ndarray] = [np.empty((0, 2), dtype=np.int64)]
    for start in range(0, len(hashes), block_size):
        block = hashes[start : start + block_size]
        distances = np.bitwise_count(block[:, None] ^ hashes[None, start:])
        rows, cols = np.nonzero(distances <= max_distance)
        rows, cols = rows + start, cols + start
        keep = cols > rows
        pairs.append(np.stack([rows[keep], cols[keep]], axis=1))
    return np.concatenate(pairs).astype(np.int64)



@dataclass
class CleaningResult:
    artworks: pd.DataFrame
    log: pd.DataFrame


def _join(values: Iterable[str]) -> str:
    return SEPARATOR.join(sorted({value for value in values if value}))


def clean_audit(audit: pd.DataFrame, cfg: CleaningConfig) -> CleaningResult:
    log: list[dict[str, object]] = []
    table = audit.copy()
    keep = pd.Series(True, index=table.index)

    def exclude(mask: pd.Series, reason: str, details: pd.Series) -> None:
        mask = mask & keep
        for path, detail in zip(table.loc[mask, "path"], details[mask], strict=True):
            log.append({"path": path, "reason": reason, "detail": detail, "kept_path": ""})
        keep[mask] = False

    exclude(table["error"] == NOT_AN_IMAGE, NOT_AN_IMAGE, table["file_name"])
    exclude(~table["readable"], UNREADABLE, table["error"])

    parsed = table["file_name"].map(_parse)
    exclude(parsed.isna(), BAD_FILENAME, table["file_name"])

    width, height = table["width"].fillna(0).astype(int), table["height"].fillna(0).astype(int)
    sizes = width.astype(str) + "x" + height.astype(str)
    exclude(np.minimum(width, height) < cfg.min_side, TOO_SMALL, sizes)

    kept = table[keep].copy()
    kept["artist_raw"] = parsed[keep].map(lambda pair: pair[0])
    kept["title"] = parsed[keep].map(lambda pair: pair[1])
    kept["artist"] = kept["artist_raw"].map(to_ascii_slug)
    kept["artwork_id"] = kept["artist"] + "_" + kept["title"]
    kept["pixels"] = kept["width"] * kept["height"]

    copies = UnionFind(kept.index)
    for column in ("sha256", "artwork_id"):
        for members in kept.groupby(column).indices.values():
            for position in members[1:]:
                copies.union(kept.index[members[0]], kept.index[position])
    kept["component"] = [copies.find(index) for index in kept.index]

    # The highest resolution is kept, then the alphabetically first path
    kept = kept.sort_values(["component", "pixels", "path"], ascending=[True, False, True])
    is_canonical = ~kept["component"].duplicated()
    canonical = kept[is_canonical].set_index("component")
    by_component = kept.groupby("component")
    canonical["styles"] = by_component["style_dir"].agg(_join)
    canonical["other_artists"] = [
        _join(a for a in others.split(SEPARATOR) if a != artist)
        for others, artist in zip(
            by_component["artist"].agg(_join), canonical["artist"], strict=True
        )
    ]

    for _, row in kept[~is_canonical].iterrows():
        kept_row = canonical.loc[row["component"]]
        same_artwork = row["artwork_id"] == kept_row["artwork_id"]
        log.append(
            {
                "path": row["path"],
                "reason": MERGED_COPY if same_artwork else EXACT_DUPLICATE,
                "detail": "" if same_artwork else f"same bytes as {kept_row['artwork_id']}",
                "kept_path": kept_row["path"],
            }
        )

    artworks, near_log = _group_near_duplicates(canonical.reset_index(drop=True), cfg)
    log.extend(near_log)

    artworks["n_styles"] = artworks["styles"].str.count(re.escape(SEPARATOR)) + 1
    artworks = artworks.sort_values("path").reset_index(drop=True)
    for column in ("width", "height", "group_size", "n_styles"):
        artworks[column] = artworks[column].astype(int)
    return CleaningResult(
        artworks=artworks[ARTWORK_COLUMNS],
        log=pd.DataFrame(log, columns=LOG_COLUMNS),
    )


def _group_near_duplicates(
    artworks: pd.DataFrame, cfg: CleaningConfig
) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    groups = UnionFind(range(len(artworks)))
    matchable = np.flatnonzero(
        (artworks["pixel_std"].to_numpy(dtype=float) >= cfg.min_pixel_std)
        & (artworks["phash"].fillna("").str.len() == 16).to_numpy()
    )
    hashes = np.array([int(h, 16) for h in artworks["phash"].iloc[matchable]], dtype=np.uint64)
    for i, j in near_duplicate_pairs(hashes, cfg.near_duplicate_max_distance):
        groups.union(int(matchable[i]), int(matchable[j]))

    artworks = artworks.assign(_root=[groups.find(i) for i in range(len(artworks))])
    artworks["group_id"] = artworks.groupby("_root")["artwork_id"].transform("min")
    artworks["group_size"] = artworks.groupby("_root")["artwork_id"].transform("size")

    log: list[dict[str, object]] = []
    if cfg.drop_near_duplicates:
        artworks = artworks.sort_values(["_root", "pixels", "path"], ascending=[True, False, True])
        first = ~artworks["_root"].duplicated()
        grouped = artworks.groupby("_root")
        styles = grouped["styles"].agg(lambda s: _join(SEPARATOR.join(s).split(SEPARATOR)))
        artists = grouped["artist"].agg(_join) + SEPARATOR + grouped["other_artists"].agg(_join)
        kept_paths = artworks[first].set_index("_root")["path"]
        for _, row in artworks[~first].iterrows():
            log.append(
                {
                    "path": row["path"],
                    "reason": NEAR_DUPLICATE,
                    "detail": f"perceptual hash close to {row['group_id']}",
                    "kept_path": kept_paths[row["_root"]],
                }
            )
        artworks = artworks[first].copy()
        artworks["styles"] = artworks["_root"].map(styles)
        artworks["other_artists"] = [
            _join(a for a in artists[root].split(SEPARATOR) if a != artist)
            for root, artist in zip(artworks["_root"], artworks["artist"], strict=True)
        ]
        artworks["group_size"] = 1
    return artworks.drop(columns="_root"), log
