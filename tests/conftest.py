"""every edge case the pipeline handles"""

from __future__ import annotations

import io
import shutil
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
import pytest
from PIL import Image


def painting(seed: int, size: tuple[int, int] = (300, 220)) -> Image.Image:
    """Smooth random image: low-frequency content gives stable, distinct perceptual hashes"""
    rng = np.random.default_rng(seed)
    coarse = rng.integers(0, 256, size=(6, 6, 3), dtype=np.uint8)
    return Image.fromarray(coarse).resize(size, Image.Resampling.BICUBIC)


def jpeg_bytes(image: Image.Image, quality: int = 90) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


def kaggle_row(root: Path, relative: str, phash: str | None = None) -> dict[str, object]:
    """A row of Kaggle's classes.csv"""
    if phash is None:
        with Image.open(root / relative) as image:
            phash = str(imagehash.phash(image))
    return {"filename": relative, "phash": phash, "subset": "train"}


@pytest.fixture
def raw_dataset(tmp_path: Path) -> Path:
    root = tmp_path / "raw"
    impressionism = root / "Impressionism"
    cubism = root / "Cubism"
    expressionism = root / "Expressionism"
    for folder in (impressionism, cubism, expressionism):
        folder.mkdir(parents=True)

    def save(folder: Path, name: str, image: Image.Image, quality: int = 90) -> Path:
        path = folder / name
        path.write_bytes(jpeg_bytes(image, quality))
        return path

    # regular paintings
    lilies = painting(1)
    save(impressionism, "claude-monet_water-lilies.jpg", lilies)
    haystacks = save(impressionism, "claude-monet_haystacks.jpg", painting(2))
    save(impressionism, "claude-monet_rouen-cathedral.jpg", painting(3))
    save(impressionism, "claude-monet_poplars_1891.jpg", painting(4))
    guitar = save(cubism, "pablo-picasso_guitar.jpg", painting(5))
    violin = save(cubism, "pablo-picasso_violin.jpg", painting(6))

    # near duplicate: same painting, resized and recompressed under another title
    save(impressionism, "claude-monet_water-lilies-1916.jpg", lilies.resize((280, 205)), 70)
    # Same hash once shrunk to 32x32, but other proportions: a different picture
    save(impressionism, "claude-monet_water-lilies-square.jpg", lilies.resize((300, 300)))
    # same artwork in two style folders (multi-style)
    shutil.copy(haystacks, expressionism / "claude-monet_haystacks.jpg")
    # same bytes under another title, then under another artist (label conflict)
    shutil.copy(guitar, cubism / "pablo-picasso_guitar-again.jpg")
    shutil.copy(violin, cubism / "georges-braque_violin-and-pitcher.jpg")
    # broken encoding in the artist name, as in the real dataset
    save(impressionism, "eugã¨ne-grasset_spring.jpg", painting(7))
    # near-uniform images must not be grouped together
    save(expressionism, "blank-artist_white-1.jpg", Image.new("RGB", (300, 200), (255, 255, 255)))
    save(expressionism, "blank-artist_white-2.jpg", Image.new("RGB", (320, 210), (250, 251, 250)))
    painting(8).convert("L").save(expressionism / "gustave-dore_engraving.jpg", format="JPEG")
    painting(9).convert("CMYK").save(expressionism / "alfons-mucha_poster.jpg", format="JPEG")

    # files to exclude
    save(impressionism, "tiny-artist_thumbnail.jpg", painting(10, (64, 48)))
    (impressionism / "corrupt-artist_broken.jpg").write_bytes(b"not a jpeg at all" * 20)
    full = jpeg_bytes(painting(11))
    (impressionism / "truncated-artist_cut.jpg").write_bytes(full[: len(full) // 2])
    save(impressionism, "nounderscore.jpg", painting(12))
    (impressionism / "Thumbs.db").write_bytes(b"\x00" * 64)

    # metadata: two correct rows, one altered hash, one file missing on disk
    rows = [
        kaggle_row(root, "Impressionism/claude-monet_water-lilies.jpg"),
        kaggle_row(root, "Impressionism/claude-monet_haystacks.jpg"),
        kaggle_row(root, "Cubism/pablo-picasso_guitar.jpg", phash="0" * 16),
        kaggle_row(root, "Impressionism/claude-monet_lost.jpg", phash="f" * 16),
    ]
    pd.DataFrame(rows).to_csv(root / "classes.csv", index=False)
    (root / "wclasses.csv").write_text("file,artist,genre,style\n", encoding="utf-8")

    (root / "notes.txt").write_text("downloaded from Kaggle", encoding="utf-8")
    (cubism / "extra").mkdir()
    return root
