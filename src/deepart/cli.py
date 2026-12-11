from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from deepart.config import load_baselines_config, load_data_config

app = typer.Typer(help="DeepArt: artist and art movement recognition", no_args_is_help=True)
data_app = typer.Typer(help="Audit and clean the WikiArt dataset", no_args_is_help=True)
app.add_typer(data_app, name="data")
features_app = typer.Typer(help="Embed the artworks with frozen backbones", no_args_is_help=True)
app.add_typer(features_app, name="features")
probe_app = typer.Typer(help="Linear probes on the embeddings (MLflow)", no_args_is_help=True)
app.add_typer(probe_app, name="probe")

ConfigOption = Annotated[
    Path, typer.Option("--config", "-c", help="YAML configuration file", exists=True)
]
BackboneOption = Annotated[
    list[str] | None,
    typer.Option("--backbone", "-b", help="Backbone name from the config (repeatable)."),
]
DeviceOption = Annotated[str | None, typer.Option(help="cuda or cpu (default: cuda if available).")]
BASELINES = Path("configs/baselines.yaml")


@data_app.command("audit")
def audit(
    config: ConfigOption = Path("configs/data.yaml"),
    raw_dir: Annotated[Path | None, typer.Option(help="Overrides paths.raw_dir")] = None,
    workers: Annotated[int | None, typer.Option(help="Parallel processes (1 = none)")] = None,
    limit: Annotated[int | None, typer.Option(help="Audit an evenly spread sample")] = None,
) -> None:
    """Check every file of the raw dataset (read-only) and write the audit table and report"""
    from deepart.data.audit import audit_report, check_against_kaggle, run_audit, save_audit

    cfg = load_data_config(config)
    raw_dir = raw_dir or cfg.paths.raw_dir
    table, unexpected = run_audit(raw_dir, workers=workers or cfg.audit.workers, limit=limit)
    kaggle = None if limit else check_against_kaggle(table, raw_dir / "classes.csv")

    save_audit(table, cfg.paths.audit_table)
    report_path = cfg.paths.reports_dir / "audit_report.md"
    _write(report_path, audit_report(table, unexpected, kaggle))

    unreadable = int((~table["readable"]).sum())
    typer.echo(f"Audited {len(table):,} files ({unreadable:,} unreadable or not images)")
    if kaggle is not None and kaggle.missing_on_disk:
        typer.secho(
            f"{len(kaggle.missing_on_disk):,} files of classes.csv are missing on disk",
            fg="yellow",
        )
    typer.echo(f"Table: {cfg.paths.audit_table}")
    typer.echo(f"Report: {report_path}")
    if limit is not None:
        typer.secho("Sample only: run without --limit before cleaning.", fg="yellow")


@data_app.command("clean")
def clean(config: ConfigOption = Path("configs/data.yaml")) -> None:
    """Apply the cleaning rules to the audit table and build the manifest with its splits"""
    from deepart.data.audit import load_audit
    from deepart.data.clean import clean_audit
    from deepart.data.split import build_manifest, build_summary, cleaning_report

    cfg = load_data_config(config)
    audit_table = load_audit(cfg.paths.audit_table)
    result = clean_audit(audit_table, cfg.cleaning)
    manifest = build_manifest(result.artworks, cfg.split)
    summary = build_summary(manifest, result.log, len(audit_table), targets=cfg.split.ratios)

    metadata = cfg.paths.metadata_dir
    metadata.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(metadata / "manifest.csv", index=False, encoding="utf-8")
    result.log.to_csv(metadata / "cleaning_log.csv", index=False, encoding="utf-8")
    _write(metadata / "summary.json", json.dumps(summary, indent=2, ensure_ascii=False))
    report_path = cfg.paths.reports_dir / "cleaning_report.md"
    report = cleaning_report(manifest, summary, cfg.cleaning.suspicious_group_size)
    _write(report_path, report)

    typer.echo(f"Kept {len(manifest):,} unique artworks out of {len(audit_table):,} files")
    typer.echo(f"Manifest: {metadata / 'manifest.csv'}")
    typer.echo(f"Report: {report_path}")
    for warning in summary["warnings"]:
        typer.secho(f"Warning: {warning}", fg="yellow")


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")


def _selected(names: list[str] | None, available: dict) -> list[str]:
    unknown = set(names or []) - set(available)
    if unknown:
        raise typer.BadParameter(f"Unknown backbone(s) {sorted(unknown)}: see {BASELINES}")
    return names or list(available)


@features_app.command("extract")
def extract(
    config: ConfigOption = BASELINES,
    backbone: BackboneOption = None,
    device: DeviceOption = None,
    limit: Annotated[int | None, typer.Option(help="Embed an evenly spread sample.")] = None,
    force: Annotated[bool, typer.Option(help="Recompute even if cached.")] = False,
) -> None:
    """Embed every artwork of the manifest with each backbone (cached in data/features/)."""
    from deepart.features import extract_features, pick_device

    cfg = load_baselines_config(config)
    typer.echo(f"Device: {pick_device(device)}")
    for name in _selected(backbone, cfg.backbones):
        path = extract_features(
            name,
            cfg.backbones[name],
            cfg.paths.manifest,
            cfg.paths.raw_dir,
            cfg.paths.features_dir,
            batch_size=cfg.extraction.batch_size,
            workers=cfg.extraction.workers,
            device=device,
            limit=limit,
            force=force,
        )
        typer.echo(f"{name}: {path}")


@probe_app.command("run")
def probe(
    config: ConfigOption = BASELINES,
    backbone: BackboneOption = None,
    device: DeviceOption = None,
) -> None:
    """Train a linear probe per backbone and task, log the runs to MLflow, write a summary."""
    from deepart.data.audit import markdown
    from deepart.probe import results_table, run_probe

    cfg = load_baselines_config(config)
    results = [
        run_probe(cfg, name, task, device=device)
        for name in _selected(backbone, cfg.backbones)
        for task in cfg.tasks
    ]
    table = results_table(results)
    report_path = cfg.paths.reports_dir / "linear_probes.md"
    _write(report_path, "# Linear probes on frozen embeddings\n\n" + markdown(table.round(4)))
    typer.echo(markdown(table.round(3)))
    typer.echo(f"\nReport: {report_path}")
    typer.echo(f"Details: uv run mlflow ui --backend-store-uri {cfg.tracking.tracking_uri}")


if __name__ == "__main__":
    app()
