"""Build a reproducible WikiArt manifest for training and evaluation.

The WikiArt directory is expected to use the following layout:

    data/wikiart/<style>/<artist>_<title>.jpg

Files sharing the same ``artist_title`` name are assigned to the same split.
This prevents the same artwork, duplicated across style folders, from leaking
from the training set into validation or test sets.
"""

from __future__ import annotations
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class Artwork:
    path: Path
    style: str
    artist: str
    title: str
    artwork_id: str


def parse_filename(path: Path) -> tuple[str, str]:
    """Extract the artist slug and title slug from a WikiArt filename."""
    try:
        artist, title = path.stem.split("_", 1)
    except ValueError as error:
        raise ValueError(
            f"Expected '<artist>_<title>{path.suffix}', got '{path.name}'"
        ) from error

    if not artist or not title:
        raise ValueError(f"Artist or title is empty in '{path.name}'")
    return artist, title


def discover_artworks(dataset_dir: Path) -> list[Artwork]:
    """Discover supported images in style directories."""
    artworks: list[Artwork] = []

    for style_dir in sorted(dataset_dir.iterdir()):
        if not style_dir.is_dir():
            continue

        for path in sorted(style_dir.iterdir()):
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            artist, title = parse_filename(path)
            artworks.append(
                Artwork(
                    path=path,
                    style=style_dir.name,
                    artist=artist,
                    title=title,
                    artwork_id=f"{artist}_{title}",
                )
            )

    if not artworks:
        raise ValueError(f"No images found in '{dataset_dir}'")
    return artworks


def _stable_fraction(value: str, seed: int) -> float:
    digest = hashlib.sha256(f"{seed}:{value}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def assign_splits(
    artworks: Iterable[Artwork],
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> dict[str, str]:
    """Assign artwork IDs to deterministic splits, grouped by artist.

    Grouping by artist before applying the stable hash gives every sufficiently
    represented artist train/validation/test examples while keeping all copies
    of a single artwork together.
    """
    if val_ratio < 0 or test_ratio < 0 or val_ratio + test_ratio >= 1:
        raise ValueError("val_ratio and test_ratio must be >= 0 and sum to < 1")

    by_artist: dict[str, set[str]] = defaultdict(set)
    for artwork in artworks:
        by_artist[artwork.artist].add(artwork.artwork_id)

    assignments: dict[str, str] = {}
    for artist, artwork_ids in by_artist.items():
        ordered = sorted(
            artwork_ids,
            key=lambda artwork_id: (_stable_fraction(artwork_id, seed), artwork_id),
        )
        count = len(ordered)

        val_count = round(count * val_ratio)
        test_count = round(count * test_ratio)

        # Preserve at least one training artwork for every artist.
        while val_count + test_count >= count and (val_count or test_count):
            if val_count >= test_count and val_count:
                val_count -= 1
            elif test_count:
                test_count -= 1

        # Artists with enough works should be measurable in both holdout sets.
        if count >= 3 and val_ratio > 0 and val_count == 0:
            val_count = 1
        if count >= 3 and test_ratio > 0 and test_count == 0:
            test_count = 1
        while val_count + test_count >= count:
            if val_count >= test_count:
                val_count -= 1
            else:
                test_count -= 1

        for index, artwork_id in enumerate(ordered):
            if index < test_count:
                split = "test"
            elif index < test_count + val_count:
                split = "val"
            else:
                split = "train"
            assignments[artwork_id] = split

    return assignments


def build_rows(
    artworks: Iterable[Artwork],
    assignments: dict[str, str],
    project_root: Path,
    min_artist_images: int,
) -> list[dict[str, str | int | bool]]:
    """Create serializable manifest rows."""
    artworks = list(artworks)
    artist_counts = Counter(artwork.artist for artwork in artworks)
    rows: list[dict[str, str | int | bool]] = []

    for artwork in artworks:
        try:
            relative_path = artwork.path.relative_to(project_root)
        except ValueError:
            relative_path = artwork.path

        rows.append(
            {
                "path": relative_path.as_posix(),
                "style": artwork.style,
                "artist": artwork.artist,
                "title": artwork.title,
                "artwork_id": artwork.artwork_id,
                "split": assignments[artwork.artwork_id],
                "artist_image_count": artist_counts[artwork.artist],
                "artist_eligible": artist_counts[artwork.artist] >= min_artist_images,
            }
        )
    return rows


def write_manifest(rows: list[dict[str, object]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build_summary(
    rows: list[dict[str, object]],
    dataset_dir: Path,
    min_artist_images: int,
) -> dict[str, object]:
    style_counts = Counter(str(row["style"]) for row in rows)
    artist_counts = Counter(str(row["artist"]) for row in rows)
    split_counts = Counter(str(row["split"]) for row in rows)
    artwork_copies = Counter(str(row["artwork_id"]) for row in rows)

    eligible_artists = {
        artist for artist, count in artist_counts.items() if count >= min_artist_images
    }
    return {
        "dataset_dir": dataset_dir.as_posix(),
        "images": len(rows),
        "unique_artworks": len(artwork_copies),
        "duplicated_artworks": sum(count > 1 for count in artwork_copies.values()),
        "styles": len(style_counts),
        "artists": len(artist_counts),
        "eligible_artists": len(eligible_artists),
        "min_artist_images": min_artist_images,
        "split_counts": dict(sorted(split_counts.items())),
        "style_counts": dict(style_counts.most_common()),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/wikiart"))
    parser.add_argument(
        "--output", type=Path, default=Path("data/metadata/wikiart_manifest.csv")
    )
    parser.add_argument(
        "--summary", type=Path, default=Path("data/metadata/wikiart_summary.json")
    )
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--min-artist-images",
        type=int,
        default=20,
        help="Minimum images required to include an artist in artist training.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = Path.cwd().resolve()
    dataset_dir = args.dataset_dir.resolve()

    artworks = discover_artworks(dataset_dir)
    assignments = assign_splits(
        artworks, val_ratio=args.val_ratio, test_ratio=args.test_ratio, seed=args.seed
    )
    rows = build_rows(
        artworks,
        assignments,
        project_root=project_root,
        min_artist_images=args.min_artist_images,
    )
    write_manifest(rows, args.output)

    summary = build_summary(rows, args.dataset_dir, args.min_artist_images)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
