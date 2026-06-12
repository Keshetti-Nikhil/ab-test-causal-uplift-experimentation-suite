"""Orchestration: generate the experiment, fit each policy, score test users, chart."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from uplift.bench import metrics as M
from uplift.data.generate import Experiment, generate
from uplift.models.learners import (
    score_response,
    score_s_learner,
    score_t_learner,
    score_treat_all,
)
from uplift.types import DataSpec, Policy, PolicyResult

_POLICIES = {
    Policy.TREAT_ALL: score_treat_all,
    Policy.RESPONSE: score_response,
    Policy.T_LEARNER: score_t_learner,
    Policy.S_LEARNER: score_s_learner,
}


def _subset(e: Experiment, idx: np.ndarray) -> Experiment:
    return replace(
        e, x=e.x[idx], treat=e.treat[idx], y=e.y[idx], tau=e.tau[idx], base_p=e.base_p[idx]
    )


def run(out_dir: Path, spec: DataSpec) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    exp = generate(spec)
    rng = np.random.default_rng(spec.seed + 1)
    n = exp.n
    perm = rng.permutation(n)
    cut = int((1 - spec.test_frac) * n)
    train = _subset(exp, perm[:cut])
    test = _subset(exp, perm[cut:])

    overall_ate = M.ate(test.treat, test.y)
    mean_tau = float(test.tau.mean())

    results: list[PolicyResult] = []
    curves: dict[str, list[list[float]]] = {}
    for policy, fn in _POLICIES.items():
        score = fn(train, test.x)
        frac, q = M.qini_curve(score, test.treat, test.y)
        curves[policy.value] = [frac.tolist(), q.tolist()]
        if policy is Policy.TREAT_ALL:
            treated_mask = np.ones(test.n, dtype=bool)
        else:
            treated_mask = M.top_budget_mask(score, spec.budget)
        results.append(
            PolicyResult(
                policy=policy,
                qini=M.qini_coefficient(score, test.treat, test.y),
                incremental_at_budget=M.incremental_at_budget(
                    score, test.treat, test.y, spec.budget
                ),
                treated_fraction=float(treated_mask.mean()),
                sleeping_dogs_treated=float((test.tau[treated_mask] < 0).mean()),
                targets_persuadables=bool(test.tau[treated_mask].mean() > mean_tau),
            )
        )

    summary = {
        "spec": spec.model_dump(),
        "n_test": int(test.n),
        "overall_ate": overall_ate,
        "mean_tau": mean_tau,
        "sleeping_dog_fraction": float((test.tau < 0).mean()),
        "results": [r.model_dump() for r in results],
        "qini_curves": curves,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    from uplift.viz.charts import render_all

    render_all(results, curves, test, spec.budget, Path("results/figures"))
    return summary
