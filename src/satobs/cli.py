"""Command line interface (filled in Phase 10: inspect, project, timeseries, decompose, invert, change, assess)."""

import typer

app = typer.Typer(help="sat-obs: satellite displacement products to calibrated statements. Not a safety determination.")


@app.callback()
def main() -> None:
    """Entry point; subcommands arrive in Phase 10."""
