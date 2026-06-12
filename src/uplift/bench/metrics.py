"""Uplift metrics: the Qini curve, the Qini coefficient, and budget incrementals.

The Qini curve answers: if we target the top fraction of users by a policy's score
and treat them, how many *incremental* conversions do we get versus leaving them
alone? It is estimated from the RCT by reweighting the control arm inside each
prefix. A policy that targets persuadables rises fast; a policy that targets sure
things tracks the random diagonal; a policy that targets sleeping dogs goes negative.
"""

from __future__ import annotations

import numpy as np


def qini_curve(
    score: np.ndarray, treat: np.ndarray, y: np.ndarray, n_points: int = 100
) -> tuple[np.ndarray, np.ndarray]:
    """Return (fraction targeted, cumulative incremental conversions)."""
    order = np.argsort(-score, kind="mergesort")
    t = treat[order].astype(float)
    yo = y[order].astype(float)
    nt = np.cumsum(t)
    nc = np.cumsum(1.0 - t)
    yt = np.cumsum(yo * t)
    yc = np.cumsum(yo * (1.0 - t))
    n = score.size
    idx = np.unique(np.linspace(1, n, n_points).astype(int)) - 1
    safe_nc = np.where(nc[idx] > 0, nc[idx], 1.0)
    qini = yt[idx] - yc[idx] * (nt[idx] / safe_nc)
    frac = (idx + 1) / n
    return frac, qini


def qini_coefficient(score: np.ndarray, treat: np.ndarray, y: np.ndarray) -> float:
    """Area between the Qini curve and the random diagonal, per user.

    Positive => the policy concentrates incremental conversions earlier than random.
    Near zero => no better than treating at random. Negative => worse than random.
    """
    frac, q = qini_curve(score, treat, y)
    frac = np.concatenate([[0.0], frac])
    q = np.concatenate([[0.0], q])
    random_line = frac * q[-1]
    area = np.trapezoid(q - random_line, frac)
    return float(area / score.size)


def incremental_at_budget(
    score: np.ndarray, treat: np.ndarray, y: np.ndarray, budget: float
) -> float:
    """Incremental conversions per targeted user when treating the top ``budget``."""
    frac, q = qini_curve(score, treat, y)
    k = int(np.searchsorted(frac, budget, side="left"))
    k = min(k, frac.size - 1)
    targeted = max(1.0, budget * score.size)
    return float(q[k] / targeted)


def top_budget_mask(score: np.ndarray, budget: float) -> np.ndarray:
    """Boolean mask of the top ``budget`` fraction of users by score."""
    k = max(1, round(budget * score.size))
    thresh = np.partition(score, -k)[-k]
    mask: np.ndarray = score >= thresh
    return mask


def ate(treat: np.ndarray, y: np.ndarray) -> float:
    """Difference-in-means average treatment effect from the RCT."""
    return float(y[treat].mean() - y[~treat].mean())
