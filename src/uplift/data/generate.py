"""Deterministic generator of a randomized A/B experiment with heterogeneous uplift.

Each user has five covariates, a baseline conversion probability (what they do if
left alone), and a treatment effect tau(x) that can be positive OR negative. The
design embeds the persuadability framework:

- persuadables  -- positive tau: convert only because they were treated.
- sure things   -- high baseline, ~zero tau: convert anyway, treating them wastes budget.
- lost causes   -- low baseline, ~zero tau: never convert, treated or not.
- sleeping dogs -- negative tau: treatment annoys them into NOT converting.

Crucially the baseline and the uplift are driven by *different, anti-correlated*
covariate directions: high-baseline users tend to have low or negative uplift. That
is what makes a response model (which targets high baseline) target the wrong people.
Treatment is assigned by a fair coin, so this is a real RCT and effects are unbiased.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from uplift.types import DataSpec


@dataclass
class Experiment:
    x: np.ndarray  # [n, 5] covariates
    treat: np.ndarray  # [n] bool treatment assignment
    y: np.ndarray  # [n] bool observed conversion
    tau: np.ndarray  # [n] true individual treatment effect (oracle, for scoring only)
    base_p: np.ndarray  # [n] true control conversion probability (oracle)

    @property
    def n(self) -> int:
        return int(self.x.shape[0])


def _sigmoid(z: np.ndarray) -> np.ndarray:
    out: np.ndarray = 1.0 / (1.0 + np.exp(-z))
    return out


def generate(spec: DataSpec) -> Experiment:
    rng = np.random.default_rng(spec.seed)
    n = spec.n_users
    x = rng.normal(0.0, 1.0, (n, 5))

    # baseline conversion: driven hard by x0, x1, so it spans a wide range. Treated
    # conversion is dominated by this baseline, which is what a response model latches.
    base_logit = -0.5 + 1.0 * x[:, 0] + 0.8 * x[:, 1] - 0.2 * x[:, 2]
    base_p = _sigmoid(base_logit)

    # uplift tau(x): driven by x2, x3 but strongly ANTI-driven by the baseline
    # directions x0, x1 -- so the high-baseline 'sure things' a response model targets
    # actually have low or negative uplift. Shifted positive so the ATE is a real win.
    tau = 0.20 * np.tanh(0.5 + 1.2 * x[:, 2] + 1.0 * x[:, 3] - 1.4 * x[:, 0] - 1.0 * x[:, 1])

    treat = rng.random(n) < spec.treat_frac
    p = np.clip(base_p + treat * tau, 0.0, 1.0)
    y = rng.random(n) < p

    return Experiment(x=x, treat=treat, y=y, tau=tau, base_p=base_p)
