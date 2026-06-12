"""Targeting policies. Each produces a per-user score; higher = treat first.

All learners are plain logistic regressions fit by gradient descent (no sklearn),
differing only in what they are trained to predict:

- treat_all: a constant score -- the naive "ship variant B to everyone" policy.
- response: P(convert | treated). Targets users likely to convert; on this data that
  means high-baseline 'sure things', not persuadables.
- t_learner: P(convert | treated) - P(convert | control), two separate models.
- s_learner: one model with treatment and treatment x covariate interactions; the
  score is the predicted difference between the treated and control arms.
"""

from __future__ import annotations

import numpy as np

from uplift.data.generate import Experiment


def _fit_logistic(x: np.ndarray, y: np.ndarray, lr: float = 0.3, iters: int = 400) -> np.ndarray:
    xb = np.column_stack([np.ones(x.shape[0]), x])
    w = np.zeros(xb.shape[1])
    yf = y.astype(float)
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-(xb @ w)))
        w += lr * xb.T @ (yf - p) / xb.shape[0]
    return w


def _predict(w: np.ndarray, x: np.ndarray) -> np.ndarray:
    xb = np.column_stack([np.ones(x.shape[0]), x])
    out: np.ndarray = 1.0 / (1.0 + np.exp(-(xb @ w)))
    return out


def score_treat_all(_train: Experiment, x_eval: np.ndarray) -> np.ndarray:
    return np.ones(x_eval.shape[0])


def score_response(train: Experiment, x_eval: np.ndarray) -> np.ndarray:
    t = train.treat
    w = _fit_logistic(train.x[t], train.y[t])
    return _predict(w, x_eval)


def score_t_learner(train: Experiment, x_eval: np.ndarray) -> np.ndarray:
    t = train.treat
    w_t = _fit_logistic(train.x[t], train.y[t])
    w_c = _fit_logistic(train.x[~t], train.y[~t])
    score: np.ndarray = _predict(w_t, x_eval) - _predict(w_c, x_eval)
    return score


def _interact(x: np.ndarray, t: np.ndarray) -> np.ndarray:
    tcol = t.astype(float)[:, None]
    return np.column_stack([x, tcol, x * tcol])


def score_s_learner(train: Experiment, x_eval: np.ndarray) -> np.ndarray:
    feat = _interact(train.x, train.treat)
    w = _fit_logistic(feat, train.y)
    n = x_eval.shape[0]
    p1 = _predict(w, _interact(x_eval, np.ones(n, dtype=bool)))
    p0 = _predict(w, _interact(x_eval, np.zeros(n, dtype=bool)))
    score: np.ndarray = p1 - p0
    return score
