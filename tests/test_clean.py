from pathlib import PurePosixPath

import numpy as np
import pytest

from deepart.config import CleaningConfig
from deepart.data.audit import NOT_AN_IMAGE, run_audit
from deepart.data.clean import (
    BAD_FILENAME,
    EXACT_DUPLICATE,
    MERGED_COPY,
    NEAR_DUPLICATE,
    TOO_SMALL,
    UNREADABLE,
    clean_audit,
    near_duplicate_pairs,
    parse_filename,
    repair_mojibake,
    to_ascii_slug,
)


def test_underscores_in_title_belong_to_the_title():
    artist, title = parse_filename(PurePosixPath("claude-monet_water-lilies_1906.jpg"))
    assert (artist, title) == ("claude-monet", "water-lilies_1906")


@pytest.mark.parametrize("name", ["nounderscore.jpg", "_title.jpg", "artist_.jpg"])
def test_invalid_names_are_rejected(name):
    with pytest.raises(ValueError):
        parse_filename(PurePosixPath(name))


@pytest.mark.parametrize(
    ("broken", "repaired", "slug"),
    [
        ("eugã¨ne-grasset", "eugène-grasset", "eugene-grasset"),
        ("joaquã\xadn-sorolla", "joaquín-sorolla", "joaquin-sorolla"),
        ("arnold-bã¶cklin", "arnold-böcklin", "arnold-bocklin"),
        ("georges-lacombeâ\xa0", "georges-lacombe\xa0", "georges-lacombe"),
        ("claude-monet", "claude-monet", "claude-monet"),
        ("georgia-o'keeffe", "georgia-o'keeffe", "georgia-o'keeffe"),
    ],
)
def test_mojibake_is_repaired(broken, repaired, slug):
    assert repair_mojibake(broken) == repaired
    assert to_ascii_slug(broken) == slug


def test_near_duplicate_pairs_respects_the_distance():
    hashes = np.array([0b0000, 0b0011, 0b1111_0000, 0b0001], dtype=np.uint64)
    pairs = {tuple(p) for p in near_duplicate_pairs(hashes, max_distance=2, block_size=2)}
    assert pairs == {(0, 1), (0, 3), (1, 3)}


@pytest.fixture
def audit_table(raw_dataset):
    table, _ = run_audit(raw_dataset, workers=1, progress=False)
    return table


def test_every_excluded_file_is_logged_with_its_reason(audit_table):
    result = clean_audit(audit_table, CleaningConfig())
    reasons = dict(zip(result.log["path"], result.log["reason"], strict=True))

    assert reasons["Impressionism/Thumbs.db"] == NOT_AN_IMAGE
    assert reasons["Impressionism/corrupt-artist_broken.jpg"] == UNREADABLE
    assert reasons["Impressionism/truncated-artist_cut.jpg"] == UNREADABLE
    assert reasons["Impressionism/nounderscore.jpg"] == BAD_FILENAME
    assert reasons["Impressionism/tiny-artist_thumbnail.jpg"] == TOO_SMALL
    haystacks = [r for p, r in reasons.items() if p.endswith("claude-monet_haystacks.jpg")]
    assert haystacks == [MERGED_COPY]
    assert reasons["Cubism/pablo-picasso_guitar.jpg"] == EXACT_DUPLICATE
    assert reasons["Cubism/pablo-picasso_violin.jpg"] == EXACT_DUPLICATE
    # Every file is either kept or logged, exactly once.
    assert len(result.artworks) + len(result.log) == len(audit_table)


def test_copies_are_merged_into_one_multi_style_artwork(audit_table):
    artworks = clean_audit(audit_table, CleaningConfig()).artworks.set_index("artwork_id")
    assert artworks.loc["claude-monet_haystacks", "styles"] == "Expressionism|Impressionism"
    assert artworks.loc["claude-monet_haystacks", "n_styles"] == 2
    # Exact duplicates keep the alphabetically first path when resolutions are equal.
    assert "pablo-picasso_guitar-again" in artworks.index
    assert "pablo-picasso_guitar" not in artworks.index


def test_identical_images_by_different_artists_are_flagged(audit_table):
    artworks = clean_audit(audit_table, CleaningConfig()).artworks.set_index("artwork_id")
    assert artworks.loc["georges-braque_violin-and-pitcher", "other_artists"] == "pablo-picasso"


def test_broken_artist_names_are_repaired(audit_table):
    artworks = clean_audit(audit_table, CleaningConfig()).artworks.set_index("artwork_id")
    assert artworks.loc["eugene-grasset_spring", "artist_raw"] == "eugã¨ne-grasset"


def test_near_duplicates_share_a_group_but_blank_images_do_not(audit_table):
    artworks = clean_audit(audit_table, CleaningConfig()).artworks.set_index("artwork_id")
    lilies = artworks.loc[["claude-monet_water-lilies", "claude-monet_water-lilies-1916"]]
    assert lilies["group_id"].nunique() == 1
    assert (lilies["group_size"] == 2).all()
    # The stretched version has a close hash but other proportions: not a copy.
    assert artworks.loc["claude-monet_water-lilies-square", "group_size"] == 1
    blanks = artworks.loc[["blank-artist_white-1", "blank-artist_white-2"]]
    assert blanks["group_id"].nunique() == 2


def test_near_duplicates_can_be_dropped(audit_table):
    result = clean_audit(audit_table, CleaningConfig(drop_near_duplicates=True))
    dropped = result.log[result.log["reason"] == NEAR_DUPLICATE]
    assert len(dropped) == 1
    assert "water-lilies" in dropped["path"].iloc[0]
    assert (result.artworks["group_size"] == 1).all()


def test_cleaning_is_deterministic(audit_table):
    first = clean_audit(audit_table, CleaningConfig())
    second = clean_audit(audit_table.sample(frac=1, random_state=0), CleaningConfig())
    assert first.artworks.equals(second.artworks)
