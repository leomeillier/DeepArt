import tempfile
import unittest
from pathlib import Path

from src.data.build_manifest import (
    Artwork,
    assign_splits,
    discover_artworks,
    parse_filename,
)


class ManifestTests(unittest.TestCase):
    def test_underscores_in_title(self):
        artist, title = parse_filename(Path("claude-monet_water-lilies_1906.jpg"))
        self.assertEqual(artist, "claude-monet")
        self.assertEqual(title, "water-lilies_1906")

    def test_copies_stay_in_same_split(self):
        artworks = [
            Artwork(Path("a.jpg"), "Cubism", "artist", "work", "artist_work"),
            Artwork(Path("b.jpg"), "Synthetic_Cubism", "artist", "work", "artist_work"),
        ]
        assignments = assign_splits(artworks, val_ratio=0.2, test_ratio=0.2, seed=42)
        self.assertEqual(set(assignments), {"artist_work"})

    def test_artist_with_three_works_is_present_in_every_split(self):
        artworks = [
            Artwork(Path(f"{index}.jpg"), "Style", "artist", str(index), f"artist_{index}")
            for index in range(3)
        ]
        assignments = assign_splits(artworks, val_ratio=0.15, test_ratio=0.15, seed=42)
        self.assertEqual(set(assignments.values()), {"train", "val", "test"})

    def test_artworks_reads_style_directories(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            style = root / "Impressionism"
            style.mkdir()
            (style / "claude-monet_water-lilies.jpg").touch()
            (style / "notes.txt").touch()

            artworks = discover_artworks(root)

        self.assertEqual(len(artworks), 1)
        self.assertEqual(artworks[0].style, "Impressionism")
        self.assertEqual(artworks[0].artist, "claude-monet")


if __name__ == "__main__":
    unittest.main()
