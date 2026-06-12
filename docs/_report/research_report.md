---
title: "Treat the Persuadable, Not the Likely: A 600k-User Uplift Arena"
subtitle: "Why a positive A/B test and a response model both point you at the wrong users"
author: "Nikhil Keshetti"
date: "2025-05-21"
---

# 1. The premise

A/B testing answers one question — does the treatment help *on average*? — and teams
routinely act on the answer by shipping the winning variant to everyone. That move is
correct only if the treatment effect is roughly uniform. When the effect is
heterogeneous, an average win can hide a large minority the treatment *harms*, and the
real decision is not "ship or not" but "ship to whom." This benchmark builds a
600,000-user randomized experiment where the average effect is genuinely positive, and
shows that both the naive "treat everyone" readout and the obvious "target likely
converters" policy lose money relative to a proper uplift model.

Everything is from scratch in NumPy: the simulator, the logistic learners, the Qini
curve, and the incremental-conversion estimator. Treatment is assigned by a fair coin,
so the experiment is a real RCT and every effect estimate is unbiased.

# 2. What the bench models

Each user has five covariates, a baseline conversion probability (their behaviour if
left alone), and an individual treatment effect tau(x) that can be positive or
negative. The four canonical persuadability types fall out of the sign and size of
tau:

- **persuadables** — positive tau: convert *because* they were treated.
- **sure things** — high baseline, ~zero tau: convert anyway; treating them is wasted
  budget.
- **lost causes** — low baseline, ~zero tau: never convert.
- **sleeping dogs** — negative tau: the treatment annoys them out of converting.

The design's load-bearing choice is that **baseline conversion and uplift are driven
by different, anti-correlated covariate directions**. The users with the highest
baseline conversion have the lowest — often negative — treatment effect. With the
default parameters the average treatment effect is **+0.034** (a real win) while
**41.5%** of users are sleeping dogs. `test_data.py` verifies the RCT balance, the
positive ATE, the presence of sleeping dogs, and the baseline⊥uplift anti-correlation.

# 3. The targeting policies

- **treat_all** — ship variant B to everyone. The policy a positive A/B test implies.
- **response** — fit P(convert | treated, x) and target the highest-scoring users.
  This is the most common "personalised" targeting in practice, and it ranks users by
  who will convert, not by who will convert *because of* the treatment.
- **t_learner** — fit P(convert | x) separately on the treated and control arms and
  rank by their difference.
- **s_learner** — fit one model with treatment and treatment×covariate interactions;
  rank by the predicted treated-minus-control difference.

All four are logistic regressions; the only difference is the estimand.

# 4. Metrics

The **Qini coefficient** measures how much better than random a policy concentrates
incremental conversions, estimated from the RCT by reweighting the control arm inside
each prefix of the ranked population. Positive is good; **zero is random; negative is
worse than random**. **Incremental conversions per treated user at the budget**
translates the Qini curve at a 30% budget into the operational number a growth team
cares about. **Sleeping dogs targeted** is the share of a policy's treated users who
have true negative uplift — the harm it is doing. The **ATE** is the plain
difference-in-means, the number an A/B test reports.

# 5. Results

| Policy | Qini | Incremental / treated user | Treated % | Sleeping dogs | Persuadables? |
|---|---|---|---|---|---|
| treat_all | −0.000 | 0.018 | 100% | 42% | no |
| response | −0.006 | −0.008 | 30% | 56% | no |
| t_learner | 0.022 | 0.101 | 30% | 0% | yes |
| s_learner | 0.023 | 0.101 | 30% | 0% | yes |

ATE = +0.034; 41.5% of users are sleeping dogs.

![Qini coefficient](../../results/figures/chart_1.png){width=49%}
![Incremental per treated user](../../results/figures/chart_2.png){width=49%}

![Sleeping dogs targeted](../../results/figures/chart_3.png){width=49%}
![Qini curves](../../results/figures/chart_4.png){width=49%}

![Baseline vs true uplift](../../results/figures/chart_5.png){width=49%}
![Heterogeneous treatment effect](../../results/figures/chart_6.png){width=49%}

# 6. The average-effect trap

The ATE is +0.034 and statistically unmistakable at this sample size, so a standard
experiment readout says ship variant B. Acting on that treats the whole population —
including the 42% of users variant B *harms* — and the incremental value per user
collapses to 0.018, because the sleeping dogs cancel much of what the persuadables
gain. A positive ATE is necessary but nowhere near sufficient: it is an average over a
distribution (chart 6) that runs from strongly negative to strongly positive, and the
average tells you nothing about the shape.

# 7. Why the response model goes negative

The most counterintuitive row is the response model: it is *worse than random*, with a
negative Qini and **negative incremental conversions**. It earns that by doing exactly
what it was asked — ranking users by predicted conversion. Because baseline conversion
and uplift are anti-correlated (chart 5), the highest-converting users are sure-things
and sleeping dogs, not persuadables. The response model spends its entire 30% budget on
people who would have converted anyway or whom the treatment repels, so it captures 56%
sleeping dogs and *destroys* conversions relative to leaving them alone. This is not a
modelling bug; a perfect conversion predictor would do the same. Predicting conversion
and predicting *incremental* conversion are different problems, and only the second one
is the targeting problem.

# 8. What the uplift learners get right

The T- and S-learners rank by the treated-minus-control difference, which is the uplift
directly. They put the budget on persuadables, capture **0% sleeping dogs**, and return
**0.101 incremental conversions per treated user** — more than five times treat-all and
infinitely better than the response model's negative figure. The two uplift learners
agree closely here because the effect is smooth and roughly monotone in the covariates;
on more interaction-heavy effects the S-learner's shared representation and the
T-learner's arm independence diverge, but both dominate the conversion-based policies.

# 9. Threats to validity

The data is simulated, so the magnitude of the response model's failure depends on how
strongly baseline and uplift are anti-correlated. The *direction* is robust: whenever
the likeliest converters are not the most persuadable — which is the usual case in
retention and promotion, where your best customers would stay anyway — response
targeting wastes budget on sure-things and risks sleeping dogs, while uplift modelling
recovers the persuadables. The simulation also assumes a clean RCT; with observational
data the uplift estimates would additionally need confounding control, which this bench
sidesteps by randomising treatment.

# 10. Takeaways

1. **A positive ATE does not tell you who to treat.** Heterogeneous effects can hide a
   large harmed minority behind a real average win.
2. **Response targeting is not uplift targeting.** Ranking by who converts lands on
   sure-things and sleeping dogs; here it is worse than random.
3. **Estimate the difference between arms.** T-/S-learners target persuadables, avoid
   sleeping dogs entirely, and 5× the incremental value of treat-all.
4. **Report Qini and sleeping-dog exposure, not just ATE and conversion AUC.** They are
   the metrics that expose who a policy is actually treating.
