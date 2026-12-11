from deepart.data.audit import (
    NOT_AN_IMAGE,
    audit_report,
    check_against_kaggle,
    load_audit,
    run_audit,
    save_audit,
)

def test_audit_flags_every_edge_case(raw_dataset):
    table, unexpected = run_audit(raw_dataset, workers=1, progress=False)
    rows = table.set_index("path")

    # classes.csv and wclasses.csv are expected at the root of the Kaggle dataset.
    assert set(unexpected) == {"notes.txt", "Cubism/extra/"}
    assert rows.loc["Impressionism/Thumbs.db", "error"] == NOT_AN_IMAGE
    assert not rows.loc["Impressionism/corrupt-artist_broken.jpg", "readable"]
    assert not rows.loc["Impressionism/truncated-artist_cut.jpg", "readable"]
    assert rows.loc["Impressionism/claude-monet_water-lilies.jpg", "readable"]

    assert rows.loc["Expressionism/gustave-dore_engraving.jpg", "is_grayscale"]
    assert rows.loc["Expressionism/alfons-mucha_poster.jpg", "mode"] == "CMYK"
    assert not rows.loc["Impressionism/claude-monet_haystacks.jpg", "is_grayscale"]
    assert rows.loc["Expressionism/blank-artist_white-1.jpg", "pixel_std"] < 1

    copy = rows.loc["Expressionism/claude-monet_haystacks.jpg", "sha256"]
    assert copy == rows.loc["Impressionism/claude-monet_haystacks.jpg", "sha256"]
    assert rows.loc["Impressionism/tiny-artist_thumbnail.jpg", "width"] == 64


def test_parallel_audit_matches_sequential(raw_dataset):
    sequential, _ = run_audit(raw_dataset, workers=1, progress=False)
    parallel, _ = run_audit(raw_dataset, workers=2, progress=False)
    assert sequential.equals(parallel)


def test_limit_samples_every_style(raw_dataset):
    table, _ = run_audit(raw_dataset, workers=1, limit=6, progress=False)
    assert len(table) == 6
    assert table["style_dir"].nunique() == 3


def test_audit_table_round_trip(raw_dataset, tmp_path):
    table, _ = run_audit(raw_dataset, workers=1, progress=False)
    save_audit(table, tmp_path / "audit.csv")
    loaded = load_audit(tmp_path / "audit.csv")
    assert loaded["readable"].tolist() == table["readable"].tolist()
    assert loaded["phash"].fillna("").tolist() == table["phash"].fillna("").tolist()


def test_check_against_kaggle_metadata(raw_dataset):
    table, unexpected = run_audit(raw_dataset, workers=1, progress=False)
    check = check_against_kaggle(table, raw_dataset / "classes.csv")

    assert check.rows == 4
    assert check.missing_on_disk == ["Impressionism/claude-monet_lost.jpg"]
    assert check.phash_identical == 2  
    assert check.phash_different == ["Cubism/pablo-picasso_guitar.jpg"]
    assert check.not_listed == int(table["readable"].sum()) - 3
    report = audit_report(table, unexpected, check)
    assert "Comparison with the Kaggle metadata" in report
    assert "claude-monet_lost.jpg" in report


def test_kaggle_check_is_skipped_without_metadata(raw_dataset, tmp_path):
    table, _ = run_audit(raw_dataset, workers=1, progress=False)
    assert check_against_kaggle(table, tmp_path / "missing.csv") is None
