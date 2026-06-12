"""Tests for the uplift metrics."""

from __future__ import annotations

import numpy as np

from uplift.bench import metrics as M


def _toy(n: int = 4000, seed: int = 0):  # type: ignore[no-untyped-def]
    rng = np.random.default_rng(seed)
    tau = rng.uniform(-0.1, 0.3, n)
    treat = rng.random(n) < 0.5
    base = 0.3
    p = np.clip(base + treat * tau, 0, 1)
    y = rng.random(n) < p
    return tau, treat, y


def test_ate_recovers_mean_tau() -> None:
    tau, treat, y = _toy(80_000)
    assert abs(M.ate(treat, y) - tau.mean()) < 0.02


def test_qini_curve_endpoints() -> None:
    tau, treat, y = _toy()
    frac, _q = M.qini_curve(np.asarray(tau), treat, y)
    assert frac[-1] == 1.0
    assert frac[0] > 0


def test_perfect_uplift_score_beats_random_qini() -> None:
    tau, treat, y = _toy(60_000)
    oracle = M.qini_coefficient(np.asarray(tau), treat, y)
    rng = np.random.default_rng(1)
    rand = M.qini_coefficient(rng.random(tau.size), treat, y)
    assert oracle > rand
    assert oracle > 0


def test_top_budget_mask_fraction() -> None:
    score = np.arange(1000).astype(float)
    mask = M.top_budget_mask(score, 0.1)
    assert abs(mask.mean() - 0.1) < 0.01
    assert mask[-1]
    assert not mask[0]


def test_incremental_higher_for_oracle_than_random() -> None:
    tau, treat, y = _toy(60_000)
    oracle = M.incremental_at_budget(np.asarray(tau), treat, y, 0.3)
    rng = np.random.default_rng(2)
    rand = M.incremental_at_budget(rng.random(tau.size), treat, y, 0.3)
    assert oracle > rand
