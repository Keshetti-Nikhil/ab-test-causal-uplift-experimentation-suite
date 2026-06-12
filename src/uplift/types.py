"""Typed specs and results for the A/B-test uplift benchmark."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field


class Policy(StrEnum):
    TREAT_ALL = "treat_all"
    RESPONSE = "response"  # target users most likely to convert (the common mistake)
    T_LEARNER = "t_learner"  # two-model uplift
    S_LEARNER = "s_learner"  # single-model uplift with treatment interactions


class DataSpec(BaseModel):
    n_users: int = Field(default=600_000, ge=10_000)
    treat_frac: float = Field(default=0.5, ge=0.1, le=0.9)  # RCT assignment probability
    budget: float = Field(default=0.30, ge=0.01, le=1.0)  # fraction of users we can treat
    test_frac: float = Field(default=0.4, ge=0.1, le=0.6)
    seed: int = Field(default=29004)


class PolicyResult(BaseModel):
    policy: Policy
    qini: float  # Qini coefficient (area vs random); negative = worse than random targeting
    incremental_at_budget: float  # incremental conversions per user treated, at the budget
    treated_fraction: float  # share of users this policy would treat
    sleeping_dogs_treated: float  # share of treated users who are actually harmed
    targets_persuadables: bool  # whether the policy concentrates on positive-uplift users
