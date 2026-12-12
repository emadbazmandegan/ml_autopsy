"""Model Autopsy command-line interface."""

import subprocess
import sys
from pathlib import Path

import click

from engine import __version__
from engine.audit import audit as analyze
from engine.ingest import demo_inputs, load_inputs
from engine.report import write_bundle
from engine.validate import ValidationError

CSV = click.Path(exists=True, dir_okay=False, readable=True, path_type=Path)
DIRECTORY = click.Path(file_okay=False, path_type=Path)


@click.group()
@click.version_option(__version__, prog_name="Model Autopsy")
def cli():
    """Model Autopsy compares binary predictions and investigates errors."""


@cli.command()
@click.option("--port", default=8501, type=click.IntRange(1, 65535), show_default=True)
def serve(port):
    """Start the dashboard on the loopback interface."""
    script = Path(__file__).resolve().parent / "ui" / "app.py"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(script),
            "--server.address=127.0.0.1",
            f"--server.port={port}",
            "--browser.gatherUsageStats=false",
        ]
    )
    if result.returncode:
        raise click.ClickException(f"Streamlit exited with code {result.returncode}.")


def files(command):
    for option in (
        click.option("-c", "--challenger", type=CSV, help="Optional predictions for model B."),
        click.option("-l", "--labels", type=CSV, help="Optional separate ground truth."),
        click.option("-p", "--predictions", type=CSV, required=True, help="Predictions for model A."),
        click.option("-d", "--dataset", type=CSV, required=True, help="Feature rows in prediction order."),
    ):
        command = option(command)
    return command


def options(command):
    for option in (
        click.option(
            "--format",
            "fmt",
            type=click.Choice(["markdown", "json", "both"]),
            default="both",
            show_default=True,
        ),
        click.option("--n-clusters", type=click.IntRange(1, 50), default=3, show_default=True),
        click.option("--min-support", type=click.IntRange(min=1), default=10, show_default=True),
        click.option(
            "-t",
            "--threshold",
            type=click.FloatRange(0, 1),
            default=0.5,
            help="Predict 1 for scores at or above this value.",
            show_default=True,
        ),
    ):
        command = option(command)
    return command


def _inputs(**sources):
    try:
        return load_inputs(**sources)
    except ValidationError as exc:
        raise click.ClickException(str(exc)) from exc


def _run(inputs, output_dir, fmt, threshold, min_support, n_clusters):
    try:
        result = analyze(inputs, threshold, min_support, n_clusters)
        paths = write_bundle(result, output_dir, fmt)
    except (ValidationError, OSError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"{len(inputs.data):,} rows · aligned by {inputs.alignment}")
    for m in result.models:
        rule = f"score ≥ {threshold:g}" if m["uses_scores"] else "fixed labels"
        click.echo(
            f"{m['name']} · {rule} · {m['errors']} errors · "
            f"{m['metrics']['accuracy']:.1%} accuracy · {m['metrics']['recall']:.1%} recall"
        )
    if result.counts:
        click.echo(" · ".join(f"{v} {k.lower()}" for k, v in result.counts.items()))
    for path in paths.values():
        click.echo(f"Wrote {path}")


@cli.command()
@files
@options
@click.option("-o", "--output-dir", type=DIRECTORY, default="autopsy_report", show_default=True)
def audit(output_dir, fmt, threshold, min_support, n_clusters, **sources):
    """Audit one model or compare two on the same labeled rows."""
    _run(_inputs(**sources), output_dir, fmt, threshold, min_support, n_clusters)


@cli.command()
@files
def validate(**sources):
    """Check the CSV schema, binary labels, probabilities and row alignment."""
    inputs = _inputs(**sources)
    click.echo(f"Validation passed\nSamples: {len(inputs.data):,}\nFeatures: {len(inputs.features)}")
    click.echo(f"Alignment: {inputs.alignment}")
    if inputs.alignment == "row order":
        click.echo("No shared ID across all files. Check the row order manually.")


@cli.command()
@options
@click.option("-o", "--output-dir", type=DIRECTORY, default="demo_report", show_default=True)
def demo(output_dir, **settings):
    """Compare held-out predictions from the bundled Adult example offline."""
    _run(demo_inputs(), output_dir, **settings)


def main():
    cli()


if __name__ == "__main__":
    main()
