"""Tests for the A/B-experiment generator."""

from __future__ import annotations

import numpy as np

from uplift.data.generate import generate
from uplift.types import DataSpec


def test_shapes() -> None:
    e = generate(DataSpec(n_users=20_000))
    assert e.x.shape == (20_000, 5)
    assert e.treat.dtype == bool
    assert e.y.dtype == bool


def test_determinism() -> None:
    a = generate(DataSpec(n_users=10_000, seed=4))
    b = generate(DataSpec(n_users=10_000, seed=4))
    assert np.array_equal(a.y, b.y)
    assert np.allclose(a.tau, b.tau)


def test_randomized_assignment_balanced() -> None:
    e = generate(DataSpec(n_users=40_000, treat_frac=0.5))
    assert abs(e.treat.mean() - 0.5) < 0.02


def test_positive_average_treatment_effect() -> None:
    # the experiment is a genuine win on average -- which is exactly the trap.
    e = generate(DataSpec(n_users=60_000, seed=2))
    assert e.tau.mean() > 0.01


def test_sleeping_dogs_exist() -> None:
    e = generate(DataSpec(n_users=60_000))
    assert (e.tau < 0).mean() > 0.2


def test_baseline_and_uplift_anticorrelated() -> None:
    # high-baseline 'sure things' have low/negative uplift; this is what fools a
    # response model into targeting the wrong users.
    e = generate(DataSpec(n_users=60_000, seed=3))
    corr = np.corrcoef(e.base_p, e.tau)[0, 1]
    assert corr < -0.2
