# ab-test-causal-uplift-experimentation-suite

[![CI](https://github.com/Keshetti-Nikhil/ab-test-causal-uplift-experimentation-suite/actions/workflows/ci.yml/badge.svg)](https://github.com/Keshetti-Nikhil/ab-test-causal-uplift-experimentation-suite/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![mypy strict](https://img.shields.io/badge/mypy-strict-2a6db2.svg)](https://mypy-lang.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A causal-uplift benchmark on a **600,000-user randomized experiment** with
heterogeneous treatment effects. It compares four targeting policies — **treat
everyone**, a **response model** (target likely converters), a **T-learner**, and an
**S-learner** (uplift models) — on the Qini coefficient, incremental conversions per
treated user, and how many **sleeping dogs** (users the treatment *harms*) each one
ends up targeting. All learners are logistic regressions written from scratch in
NumPy; treatment is randomized, so every effect is unbiased.

> **Headline finding — a positive A/B test hides who you should treat, and the
> obvious targeting policy loses money.** The experiment "wins" on average (**ATE
> +0.034**), so a classic A/B readout says *ship variant B to everyone*. But **42% of
> users are sleeping dogs** whom B actively harms. Targeting the users *most likely to
> convert* — the standard "response model" — is **worse than random** (Qini −0.006,
> **−0.008 incremental conversions per treated user**) because the likeliest
> converters are sure-things and sleeping dogs, not persuadables. Only the uplift
> learners target the right people: the **T-learner delivers +0.101 incremental
> conversions per treated user (5× treat-all) at a 30% budget, with 0% sleeping dogs
> targeted.**

## Results (600k users · 240k test · randomized 50/50 · 30% budget · seed 29004)

| Policy | Qini | Incremental / treated user | Treated % | Sleeping dogs targeted | Targets persuadables? |
|---|---|---|---|---|---|
| treat_all | −0.000 | 0.018 | 100% | 42% | no |
| response | **−0.006** | **−0.008** | 30% | **56%** | no |
| **t_learner** | **0.022** | **0.101** | 30% | **0%** | yes |
| s_learner | 0.023 | 0.101 | 30% | 0% | yes |

*ATE = +0.034 (the experiment is a real average win). Qini < 0 means a policy
concentrates incremental conversions* worse *than random targeting.*

## Why response targeting backfires

The data embeds the persuadability framework — persuadables (treatment converts
them), sure-things (convert anyway), lost-causes (never convert), and sleeping-dogs
(treatment *stops* them converting) — and, crucially, makes **baseline conversion and
uplift anti-correlated**: the users most likely to convert have the *lowest* (often
negative) treatment effect. A response model ranks users by predicted conversion, so
it marches straight onto the sure-things and sleeping-dogs and away from the
persuadables. It treats 56% sleeping dogs and produces *negative* incremental value.

The T-/S-learners estimate the *difference* between the treated and control arms, so
they rank by uplift directly, concentrate the budget on persuadables, and avoid the
sleeping dogs entirely. The lesson is the central one in modern experimentation:
**optimize for who you can *change*, not for who will convert.** A high ATE and a good
response model can both point you at the wrong users.

## Architecture

```mermaid
flowchart LR
    G[generate: RCT, heterogeneous tau] --> S[train/test split]
    S --> A[treat_all]
    S --> B[response model]
    S --> C[t_learner]
    S --> D[s_learner]
    A & B & C & D --> M[Qini / incremental@budget / sleeping-dog targeting]
    M --> R[runs/latest/summary.json]
    M --> F[results/figures/*.png]
```

## Charts

| | |
|---|---|
| ![qini coefficient](results/figures/chart_1.png) | ![incremental](results/figures/chart_2.png) |
| ![sleeping dogs](results/figures/chart_3.png) | ![qini curves](results/figures/chart_4.png) |
| ![baseline vs uplift](results/figures/chart_5.png) | ![uplift distribution](results/figures/chart_6.png) |

## Test pyramid

- `test_data.py` — shapes, determinism, balanced RCT, positive ATE, sleeping dogs exist, baseline⊥uplift anti-correlation
- `test_metrics.py` — ATE recovers mean τ, Qini curve endpoints, oracle beats random Qini, top-budget mask, incremental ordering
- `test_learners.py` — score shapes, T-learner targets persuadables, response targets sure-things, T-learner Qini beats response, response not better than random
- `test_runner.py` — end-to-end summary + 6 figures, uplift learners win and avoid sleeping dogs

18 tests, `mypy --strict` clean, `ruff` clean.

## Quickstart

```bash
make install        # uv sync --extra dev
make bench          # 600k users -> runs/latest/summary.json + results/figures/*.png
make test           # 18 tests
uplift info         # experiment spec
```

Deterministic and fully offline (seeded NumPy); the logistic learners, the Qini
curve, and the incremental-conversion estimator are all in `src/uplift`.

## Report

A deep write-up — the persuadability model, the baseline⊥uplift anti-correlation, the
Qini estimator, and why response targeting goes negative — is at
[`docs/research_report.pdf`](docs/research_report.pdf).

## License

MIT
