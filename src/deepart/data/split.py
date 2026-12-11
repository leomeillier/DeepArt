"""assign reproducible train/val/test splits

split (seen artists)
    Stratified by artist: every artist with at least three groups appears in train, val and
    test. This is the protocol for artist recognition, and the usual one for style.

split_unseen_artists
    Artist-disjoint: all the works of an artist (and of artists linked to them through
    duplicates) land in the same split, with a multi-label stratification on styles. It
    measures whether a model recognises a style in painters it has never seen, without the
    "recognise the painter, deduce the style" shortcut.
"""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping

import pandas as pd

from deepart.config import SplitConfig
from deepart.data.audit import markdown, report_header
from deepart.data.clean import REASONS, SEPARATOR, UnionFind, repair_mojibake

SPLITS = ("train", "val", "test")
PROTOCOLS = {
    "split": "Splits - seen artists (default protocol)",
    "split_unseen_artists": "Splits - unseen artists",
}


def stable_fraction(value: str, seed: int) -> float:
    digest = hashlib.sha256(f"{seed}:{value}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def _ordered(units: Iterable[str], seed: int) -> list[str]:
    return sorted(set(units), key=lambda unit: (stable_fraction(unit, seed), unit))


def split_per_stratum(
    strata: Mapping[str, Iterable[str]], val_ratio: float, test_ratio: float, seed: int
) -> dict[str, str]:
    assignments: dict[str, str] = {}
    for units in strata.values():
        ordered = _ordered(units, seed)
        count = len(ordered)
        val_count = round(count * val_ratio)
        test_count = round(count * test_ratio)
        if count >= 3:
            val_count = max(val_count, int(val_ratio > 0))
            test_count = max(test_count, int(test_ratio > 0))
        while val_count + test_count >= count and (val_count or test_count):
            if val_count >= test_count:
                val_count -= 1
            else:
                test_count -= 1

        for index, unit in enumerate(ordered):
            if index < test_count:
                assignments[unit] = "test"
            elif index < test_count + val_count:
                assignments[unit] = "val"
            else:
                assignments[unit] = "train"
    return assignments


def split_multilabel(
    units: Mapping[str, Mapping[str, int]], val_ratio: float, test_ratio: float, seed: int
) -> dict[str, str]:
    ratios = {"train": 1 - val_ratio - test_ratio, "val": val_ratio, "test": test_ratio}
    totals: Counter[str] = Counter()
    for counts in units.values():
        totals.update(counts)
    demand = {s: {label: ratios[s] * n for label, n in totals.items()} for s in SPLITS}
    overall = {s: ratios[s] * sum(totals.values()) for s in SPLITS}
    remaining = Counter(totals)
    pending = set(units)
    assignments: dict[str, str] = {}

    while pending:
        label = min((n, name) for name, n in remaining.items() if n > 0)[1]
        candidates = [unit for unit in pending if units[unit].get(label, 0) > 0]
        candidates.sort(key=lambda u: (-sum(units[u].values()), stable_fraction(u, seed), u))
        for unit in candidates:
            split = max(SPLITS, key=lambda s: (demand[s][label], overall[s], -SPLITS.index(s)))
            assignments[unit] = split
            for name, n in units[unit].items():
                demand[split][name] -= n
                remaining[name] -= n
            overall[split] -= sum(units[unit].values())
            pending.discard(unit)
    return assignments


def _main_value(values: Iterable[str]) -> str:
    counts = Counter(values)
    return min(counts, key=lambda value: (-counts[value], value))


def build_manifest(artworks: pd.DataFrame, cfg: SplitConfig) -> pd.DataFrame:
    manifest = artworks.copy()
    has_conflict = manifest["other_artists"].fillna("") != ""

    counts = manifest.loc[~has_conflict, "artist"].value_counts()
    manifest["artist_artworks"] = manifest["artist"].map(counts).fillna(0).astype(int)
    manifest["artist_eligible"] = (manifest["artist_artworks"] >= cfg.min_artist_images) & (
        ~has_conflict
    )

    group_artist = manifest.groupby("group_id")["artist"].agg(_main_value)
    strata: dict[str, list[str]] = defaultdict(list)
    for group_id, artist in group_artist.items():
        strata[artist].append(group_id)
    seen = split_per_stratum(strata, cfg.val_ratio, cfg.test_ratio, cfg.seed)
    manifest["split"] = manifest["group_id"].map(seen)

    links = UnionFind(manifest["artist"])
    for artist, others in zip(
        manifest["artist"], manifest["other_artists"].fillna(""), strict=True
    ):
        for other in filter(None, others.split(SEPARATOR)):
            links.union(artist, other)
    for artists in manifest.groupby("group_id")["artist"].unique():
        for other in artists[1:]:
            links.union(artists[0], other)

    manifest["artist_cluster"] = [links.find(artist) for artist in manifest["artist"]]
    clusters = {
        str(cluster): Counter(SEPARATOR.join(rows["styles"]).split(SEPARATOR))
        for cluster, rows in manifest.groupby("artist_cluster")
    }
    unseen = split_multilabel(clusters, cfg.val_ratio, cfg.test_ratio, cfg.seed)
    manifest["split_unseen_artists"] = manifest["artist_cluster"].map(unseen)
    return manifest.drop(columns="artist_cluster")


def explode_styles(manifest: pd.DataFrame) -> pd.DataFrame:
    """One row per (artwork, style): handy for per-style statistics."""
    return manifest.assign(style=manifest["styles"].str.split(SEPARATOR)).explode("style")


def _style_table(manifest: pd.DataFrame, protocol: str) -> pd.DataFrame:
    exploded = explode_styles(manifest)
    table = pd.crosstab(exploded["style"], exploded[protocol])
    return table.reindex(columns=list(SPLITS), fill_value=0)


def build_summary(
    manifest: pd.DataFrame,
    log: pd.DataFrame,
    audited_files: int,
    targets: Mapping[str, float],
    tolerance: float = 0.10,
) -> dict:
    """Key figures, plus warnings for styles missing from a split or far from the ratios"""
    exploded = explode_styles(manifest)
    groups = manifest[manifest["group_size"] > 1]
    summary: dict[str, object] = {
        "audited_files": audited_files,
        "artworks": len(manifest),
        "excluded_or_merged": {reason: int((log["reason"] == reason).sum()) for reason in REASONS},
        "multi_style_artworks": int((manifest["n_styles"] > 1).sum()),
        "styles": int(exploded["style"].nunique()),
        "style_counts": exploded["style"].value_counts().to_dict(),
        "artists": int(manifest["artist"].nunique()),
        "repaired_artist_names": sorted(
            {a for a in manifest["artist_raw"] if repair_mojibake(a) != a}
        ),
        "artist_conflicts": int((manifest["other_artists"] != "").sum()),
        "eligible_artists": int(manifest.loc[manifest["artist_eligible"], "artist"].nunique()),
        "near_duplicate_groups": int(groups["group_id"].nunique()),
        "artworks_in_near_duplicate_groups": len(groups),
        "grayscale_artworks": int(manifest["is_grayscale"].sum()),
    }
    warnings: list[str] = []
    for protocol in PROTOCOLS:
        summary[f"{protocol}_counts"] = {s: int((manifest[protocol] == s).sum()) for s in SPLITS}
        for style, row in _style_table(manifest, protocol).iterrows():
            shares = row / row.sum()
            if missing := [s for s in SPLITS if row[s] == 0]:
                warnings.append(f"{protocol}: style '{style}' has no image in {missing}")
            elif any(abs(shares[s] - targets[s]) > tolerance for s in SPLITS):
                detail = ", ".join(f"{s} {shares[s]:.0%}" for s in SPLITS)
                warnings.append(f"{protocol}: style '{style}' is unbalanced ({detail})")
    summary["warnings"] = warnings
    return summary


def cleaning_report(manifest: pd.DataFrame, summary: dict, suspicious_group_size: int) -> str:
    result = [
        ("Files audited", summary["audited_files"]),
        ("Unique artworks kept", summary["artworks"]),
        ("Artworks with several styles", summary["multi_style_artworks"]),
        ("Artists", summary["artists"]),
        ("Artists eligible for the artist task", summary["eligible_artists"]),
        ("Artist names with a broken encoding (repaired)", len(summary["repaired_artist_names"])),
        ("Artworks with conflicting artist labels", summary["artist_conflicts"]),
        ("Near-duplicate groups", summary["near_duplicate_groups"]),
        ("Artworks inside those groups", summary["artworks_in_near_duplicate_groups"]),
    ]
    excluded = pd.DataFrame(summary["excluded_or_merged"].items(), columns=["Reason", "Files"])
    lines = report_header("Dataset cleaning and splits")
    lines += ["## Result", "", markdown(pd.DataFrame(result, columns=["", "Count"])), ""]
    lines += ["## Excluded or merged files", "", markdown(excluded), ""]
    lines += ["Every file is listed with its reason in `data/metadata/cleaning_log.csv`.", ""]

    if summary["warnings"]:
        lines += ["## Warnings", ""] + [f"- {w}" for w in summary["warnings"]] + [""]
        lines += [
            "In the unseen-artists protocol a style painted mostly by one or two artists cannot",
            "be balanced: those artists move as a whole. Report its scores separately, or merge",
            "it with a parent style (e.g. the Cubism sub-styles) for this protocol.",
            "",
        ]

    for protocol, title in PROTOCOLS.items():
        table = _style_table(manifest, protocol).rename_axis("Style").reset_index()
        lines += [f"## {title}", "", markdown(table), ""]
        lines += [f"Artworks per split: {summary[f'{protocol}_counts']}", ""]

    if summary["repaired_artist_names"]:
        lines += ["## Repaired artist names", ""]
        repaired = manifest.drop_duplicates("artist_raw")
        repaired = repaired[repaired["artist_raw"].isin(summary["repaired_artist_names"])]
        lines += [f"- `{r.artist_raw}` -> `{r.artist}`" for r in repaired.itertuples()] + [""]

    groups = manifest[manifest["group_size"] > 1]
    if len(groups):
        rows = []
        for _, members in groups.groupby("group_id"):
            artists = sorted(set(members["artist"]))
            suspicious = len(artists) > 1 or len(members) > suspicious_group_size
            files = "<br>".join(f"`{p}`" for p in members["path"].head(4))
            rows.append((not suspicious, -len(members), len(members), ", ".join(artists), files))
        table = pd.DataFrame(sorted(rows)[:40], columns=["_", "__", "Size", "Artists", "Files"])
        lines += [
            "## Near-duplicate groups to review",
            "",
            "Groups mixing several artists, or unusually large, are listed first: they are the",
            "most likely to reveal a wrong attribution or a hash collision.",
            "",
            markdown(table.drop(columns=["_", "__"])),
            "",
        ]

    conflicts = manifest.loc[manifest["other_artists"] != "", ["path", "artist", "other_artists"]]
    if len(conflicts):
        conflicts = conflicts.assign(
            other_artists=conflicts["other_artists"].str.replace("|", ", ", regex=False)
        )
        conflicts.columns = ["Kept file", "Artist", "Other artists"]
        lines += ["## Identical images attributed to different artists", ""]
        lines += [markdown(conflicts.head(40)), ""]
    return "\n".join(lines)
