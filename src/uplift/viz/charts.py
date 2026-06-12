"""Six charts for the uplift arena. Palette 'Experiment Plum', unique to this repo."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from cycler import cycler

from uplift.data.generate import Experiment
from uplift.types import PolicyResult

_COLORS = ("#3D2C5F", "#7B5EA7", "#B084CC", "#E0A458", "#C44E6B", "#4C9F87")
_BG, _GRID, _ACCENT = "#F6F2F8", "#DDD3E4", "#C44E6B"


def _style() -> None:
    matplotlib.rcParams.update(
        {
            "figure.facecolor": _BG,
            "axes.facecolor": _BG,
            "savefig.facecolor": _BG,
            "axes.edgecolor": _GRID,
            "axes.grid": True,
            "grid.color": _GRID,
            "grid.alpha": 0.7,
            "axes.prop_cycle": cycler(color=list(_COLORS)),
            "font.size": 10,
            "axes.titlesize": 13,
        }
    )


def render_all(
    results: list[PolicyResult],
    curves: dict[str, list[list[float]]],
    test: Experiment,
    budget: float,
    out: Path,
) -> None:
    _style()
    out.mkdir(parents=True, exist_ok=True)
    names = [r.policy.value for r in results]

    def bars(vals: list[float], title: str, ylabel: str, fname: str, accent: str = "max") -> None:
        fig, ax = plt.subplots(figsize=(7.8, 4.6))
        b = ax.bar(names, vals, color=_COLORS[: len(names)])
        pick = int(np.argmax(vals)) if accent == "max" else int(np.argmin(vals))
        b[pick].set_color(_ACCENT)
        ax.axhline(0, color=_GRID, lw=1)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=18, ha="right")
        ax.set(ylabel=ylabel, title=title)
        fig.tight_layout()
        fig.savefig(out / fname, dpi=130)
        plt.close(fig)

    bars([r.qini for r in results], "Qini coefficient (higher better)", "Qini", "chart_1.png")
    bars(
        [r.incremental_at_budget for r in results],
        f"Incremental conversions per treated user @ top {budget:.0%}",
        "incremental / user",
        "chart_2.png",
    )
    bars(
        [r.sleeping_dogs_treated for r in results],
        "Share of targeted users who are sleeping dogs (harmed)",
        "fraction",
        "chart_3.png",
        "min",
    )

    # 4. Qini curves.
    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    for i, (name, (frac, q)) in enumerate(curves.items()):
        ax.plot(frac, q, color=_COLORS[i], label=name)
    ax.plot([0, 1], [0, curves["treat_all"][1][-1]], "--", color=_GRID, label="random")
    ax.set(xlabel="fraction targeted", ylabel="incremental conversions", title="Qini curves")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "chart_4.png", dpi=130)
    plt.close(fig)

    # 5. the trap: true uplift vs baseline conversion, sized by who response targets.
    rng = np.random.default_rng(0)
    idx = rng.choice(test.n, size=min(4000, test.n), replace=False)
    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    sc = ax.scatter(test.base_p[idx], test.tau[idx], c=test.tau[idx], cmap="coolwarm_r", s=8)
    ax.axhline(0, color=_GRID, lw=1)
    ax.set(
        xlabel="baseline conversion prob",
        ylabel="true uplift tau",
        title="High-baseline users have low/negative uplift",
    )
    fig.colorbar(sc, ax=ax, label="tau")
    fig.tight_layout()
    fig.savefig(out / "chart_5.png", dpi=130)
    plt.close(fig)

    # 6. uplift distribution: persuadables vs sleeping dogs.
    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    ax.hist(test.tau, bins=60, color=_COLORS[1])
    ax.axvline(0, color=_ACCENT, lw=2, label="zero uplift")
    ax.set(xlabel="true uplift tau", ylabel="users", title="Heterogeneous treatment effect")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "chart_6.png", dpi=130)
    plt.close(fig)
