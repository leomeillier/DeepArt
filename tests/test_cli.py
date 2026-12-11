import json

import pandas as pd
import yaml
from typer.testing import CliRunner

from deepart.cli import app


def test_audit_then_clean_writes_every_output(raw_dataset, tmp_path):
    config = tmp_path / "data.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "paths": {
                    "raw_dir": str(raw_dataset),
                    "interim_dir": str(tmp_path / "interim"),
                    "metadata_dir": str(tmp_path / "metadata"),
                    "reports_dir": str(tmp_path / "reports"),
                },
                "split": {"min_artist_images": 2},
            }
        ),
        encoding="utf-8",
    )
    runner = CliRunner()

    audit = runner.invoke(app, ["data", "audit", "--config", str(config), "--workers", "1"])
    assert audit.exit_code == 0, audit.output
    clean = runner.invoke(app, ["data", "clean", "--config", str(config)])
    assert clean.exit_code == 0, clean.output

    manifest = pd.read_csv(tmp_path / "metadata" / "manifest.csv", keep_default_na=False)
    log = pd.read_csv(tmp_path / "metadata" / "cleaning_log.csv", keep_default_na=False)
    summary = json.loads((tmp_path / "metadata" / "summary.json").read_text(encoding="utf-8"))
    assert summary["artworks"] == len(manifest)
    assert len(manifest) + len(log) == summary["audited_files"]
    assert (tmp_path / "reports" / "audit_report.md").exists()
    assert "Near-duplicate groups to review" in (
        tmp_path / "reports" / "cleaning_report.md"
    ).read_text(encoding="utf-8")
