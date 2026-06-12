"""Typer CLI: ``uplift info`` and ``uplift bench``."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import typer
from rich.console import Console
from rich.table import Table

from uplift.runner import run
from uplift.types import DataSpec

app = typer.Typer(add_completion=False, help="A/B-test causal-uplift benchmark.")
console = Console()


@app.command()
def info() -> None:
    spec = DataSpec()
    console.print(f"[bold]Users:[/bold] {spec.n_users:,}  treat frac: {spec.treat_frac}")
    console.print(f"Budget: top {spec.budget:.0%}  seed: {spec.seed}")


@app.command()
def bench(
    out_dir: Path = typer.Option(Path("runs/latest")),
    n_users: int = typer.Option(600_000),
    seed: int = typer.Option(29004),
) -> None:
    spec = DataSpec(n_users=n_users, seed=seed)
    summary = run(out_dir, spec)
    console.print(
        f"Overall ATE = {cast('float', summary['overall_ate']):.4f}  "
        f"(sleeping dogs: {cast('float', summary['sleeping_dog_fraction']):.1%} of users)"
    )
    table = Table(title=f"Uplift targeting — {summary['n_test']:,} test users")
    for col in ("policy", "Qini", "incr@budget", "treated%", "sleeping dogs%", "persuadables?"):
        table.add_column(col)
    for r in cast("list[dict[str, Any]]", summary["results"]):
        table.add_row(
            r["policy"],
            f"{r['qini']:.4f}",
            f"{r['incremental_at_budget']:.4f}",
            f"{r['treated_fraction']:.0%}",
            f"{r['sleeping_dogs_treated']:.0%}",
            "yes" if r["targets_persuadables"] else "no",
        )
    console.print(table)


if __name__ == "__main__":
    app()
