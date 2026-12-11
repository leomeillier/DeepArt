import numpy as np
import pandas as pd
import pytest

from deepart.config import CleaningConfig, SplitConfig
from deepart.data.audit import run_audit
from deepart.data.clean import clean_audit
from deepart.data.split import (
    EXCLUDED,
    build_manifest,
    build_summary,
    cleaning_report,
    split_multilabel,
    split_per_stratum,
)


def test_artist_with_three_works_is_present_in_every_split():
    assignments = split_per_stratum({"artist": ["a", "b", "c"]}, 0.15, 0.15, seed=42)
    assert set(assignments.values()) == {"train", "val", "test"}


def test_single_work_artist_stays_in_train():
    assert split_per_stratum({"artist": ["a"]}, 0.15, 0.15, seed=42) == {"a": "train"}


def test_multilabel_split_follows_the_ratios_and_covers_rare_labels():
    rng = np.random.default_rng(0)
    units = {}
    for i in range(400):
        counts = {"common": int(rng.integers(1, 60))}
        if i % 40 == 0:  # a rare style spread over 10 units only
            counts["rare"] = int(rng.integers(1, 5))
        units[f"artist-{i}"] = counts
    assignments = split_multilabel(units, 0.15, 0.15, seed=42)

    weights = pd.Series({u: sum(c.values()) for u, c in units.items()})
    shares = weights.groupby(pd.Series(assignments)).sum() / weights.sum()
    assert shares["train"] == pytest.approx(0.70, abs=0.02)
    assert shares["val"] == pytest.approx(0.15, abs=0.02)
    assert shares["test"] == pytest.approx(0.15, abs=0.02)
    rare_splits = {assignments[u] for u, c in units.items() if "rare" in c}
    assert rare_splits == {"train", "val", "test"}


def synthetic_artworks(n_artists=60, seed=0):
    """Many artists with near-duplicate groups, including one group shared by two artists"""
    rng = np.random.default_rng(seed)
    rows = []
    for a in range(n_artists):
        for w in range(int(rng.integers(1, 40))):
            group = f"artist-{a}_work-{w // 3}"
            rows.append((f"artist-{a}", f"artist-{a}_work-{w}", group, f"Style-{a % 5}"))
    rows.append(("artist-999", "artist-999_copy", "artist-0_work-0", "Style-0"))
    frame = pd.DataFrame(rows, columns=["artist", "artwork_id", "group_id", "styles"])
    return frame.assign(other_artists="")


@pytest.mark.parametrize("protocol", ["split", "split_unseen_artists"])
def test_groups_never_cross_splits(protocol):
    manifest = build_manifest(synthetic_artworks(), SplitConfig())
    kept = manifest[manifest[protocol] != EXCLUDED]
    assert (kept.groupby("group_id")[protocol].nunique() == 1).all()


def test_unseen_artists_protocol_is_artist_disjoint():
    manifest = build_manifest(synthetic_artworks(), SplitConfig())
    kept = manifest[manifest["split_unseen_artists"] != EXCLUDED]
    assert (kept.groupby("artist")["split_unseen_artists"].nunique() == 1).all()


def test_near_duplicates_across_splits_are_excluded_not_chained():
    manifest = build_manifest(synthetic_artworks(), SplitConfig()).set_index("artwork_id")
    split_of = manifest.groupby("artist")["split_unseen_artists"].agg(
        lambda s: s[s != EXCLUDED].iloc[0] if (s != EXCLUDED).any() else EXCLUDED
    )
    # artist-999's only work is a copy of artist-0's: it is kept only in artist-0's split
    copy = manifest.loc["artist-999_copy", "split_unseen_artists"]
    assert copy in (split_of["artist-0"], EXCLUDED)
    # Only that copy can be excluded: artists are no longer chained together
    assert (manifest["split_unseen_artists"] == EXCLUDED).sum() <= 1


def test_splits_are_reproducible_and_depend_on_the_seed():
    artworks = synthetic_artworks()
    first = build_manifest(artworks, SplitConfig(seed=1)).set_index("artwork_id")
    again = build_manifest(artworks.sample(frac=1, random_state=3), SplitConfig(seed=1))
    other = build_manifest(artworks, SplitConfig(seed=2)).set_index("artwork_id")
    assert first["split"].equals(again.set_index("artwork_id").loc[first.index, "split"])
    assert not first["split"].equals(other.loc[first.index, "split"])


def test_artist_eligibility_ignores_conflicting_labels():
    artworks = synthetic_artworks()
    artworks.loc[0, "other_artists"] = "someone-else"
    manifest = build_manifest(artworks, SplitConfig(min_artist_images=1))
    assert not manifest.loc[0, "artist_eligible"]
    assert manifest.loc[1:, "artist_eligible"].all()


def test_pipeline_and_report_on_synthetic_dataset(raw_dataset):
    table, _ = run_audit(raw_dataset, workers=1, progress=False)
    result = clean_audit(table, CleaningConfig())
    cfg = SplitConfig(min_artist_images=2)
    manifest = build_manifest(result.artworks, cfg)
    assert manifest["split"].notna().all()
    assert manifest["split_unseen_artists"].notna().all()
    assert manifest.set_index("artist")["artist_eligible"].loc["claude-monet"].all()

    summary = build_summary(manifest, result.log, len(table), targets=cfg.ratios)
    assert summary["repaired_artist_names"] == ["eugã¨ne-grasset"]
    report = cleaning_report(manifest, summary, suspicious_group_size=10)
    assert "`eugã¨ne-grasset` -> `eugene-grasset`" in report
    assert "pablo-picasso" in report  # identical images by two artists are listed
