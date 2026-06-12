"""End-to-end smoke test for the runner."""

from __future__ import annotations

import json
from pathlib import Path

from uplift.runner import run
from uplift.types import DataSpec


def test_run_writes_summary_and_figures(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "runs" / "latest"
    run(out, DataSpec(n_users=60_000))
    assert (out / "summary.json").exists()
    data = json.loads((out / "summary.json").read_text())
    assert len(data["results"]) == 4
    figs = list((tmp_path / "results" / "figures").glob("chart_*.png"))
    assert len(figs) == 6


def test_uplift_learners_win_and_avoid_sleeping_dogs(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.chdir(tmp_path)
    summary = run(tmp_path / "r", DataSpec(n_users=120_000))
    by = {r["policy"]: r for r in summary["results"]}
    assert summary["overall_ate"] > 0  # the experiment "wins" on average
    # uplift targeting beats both treat-all and the response model on Qini...
    assert by["t_learner"]["qini"] > by["treat_all"]["qini"]
    assert by["t_learner"]["qini"] > by["response"]["qini"]
    # ...and concentrates on persuadables instead of sleeping dogs.
    assert by["t_learner"]["sleeping_dogs_treated"] < by["response"]["sleeping_dogs_treated"]
