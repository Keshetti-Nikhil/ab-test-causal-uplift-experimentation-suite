"""Tests for the targeting policies and the headline contrasts."""

from __future__ import annotations

from uplift.bench import metrics as M
from uplift.data.generate import generate
from uplift.models.learners import (
    score_response,
    score_s_learner,
    score_t_learner,
    score_treat_all,
)
from uplift.types import DataSpec


def _exp(n: int = 120_000, seed: int = 5):  # type: ignore[no-untyped-def]
    return generate(DataSpec(n_users=n, seed=seed))


def test_score_shapes() -> None:
    e = _exp(20_000)
    for fn in (score_treat_all, score_response, score_t_learner, score_s_learner):
        s = fn(e, e.x)
        assert s.shape == (e.n,)


def test_t_learner_targets_persuadables() -> None:
    e = _exp()
    s = score_t_learner(e, e.x)
    top = M.top_budget_mask(s, 0.3)
    # the top-scored users should have much higher true uplift than average.
    assert e.tau[top].mean() > e.tau.mean() + 0.05


def test_response_targets_sure_things_not_persuadables() -> None:
    # targeting likely converters lands on low/negative-uplift users.
    e = _exp()
    s = score_response(e, e.x)
    top = M.top_budget_mask(s, 0.3)
    assert e.tau[top].mean() < e.tau.mean()


def test_t_learner_qini_beats_response() -> None:
    e = _exp()
    q_t = M.qini_coefficient(score_t_learner(e, e.x), e.treat, e.y)
    q_r = M.qini_coefficient(score_response(e, e.x), e.treat, e.y)
    assert q_t > q_r


def test_response_qini_not_better_than_random() -> None:
    # the strong claim: a response model is no better than -- here worse than -- random.
    e = _exp()
    q_r = M.qini_coefficient(score_response(e, e.x), e.treat, e.y)
    assert q_r < 0.01
