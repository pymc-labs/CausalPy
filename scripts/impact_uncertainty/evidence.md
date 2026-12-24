# Which gap did the interval cover?

A campaign launched on Monday. Revenue was £110k. The untreated forecast had a mean of £100k. The estimated gap is £10k. If the mean is known exactly, the gap from the mean is known exactly too. Yet untreated Mondays vary. If the untreated **outcome** has a central prediction interval of £80k to £120k, subtraction gives a range from −£10k to +£30k. The interpretation of that range matters as much as its width.

## Four questions behind one number

Let D contain the pre-period data and the specified path of unaffected controls. Let y be the observed treated outcome, m the true untreated conditional mean given parameters and D, S the observation mean on a sampled untreated state path, and Y₀ the missing untreated outcome.

| Question | Quantity | What varies across draws? |
| --- | --- | --- |
| How far above the expected baseline was the observation? | y − m | Unknown parameters. Integrate over the forecast-origin state, future innovations and observation error. |
| How far above a possible underlying signal was it? | y − S | Parameters and the latent state trajectory. The observed side still contains measurement error. |
| How far above a possible untreated observation was it? | y − Y₀ | A joint forecast of the untreated path including residual variation, conditional on D. |
| How did treatment change the expected response? | E[Y₁ given D] − E[Y₀ given D] | Requires estimating both means or their contrast, for example via a treatment coefficient under an additive model. |

The first three share the same posterior mean for an absolute gap when they integrate the same observation law, information and scenario on the outcome scale. This follows by iterated expectation. A fitted mean evaluated at average parameters can differ for nonlinear models. The fourth question averages the treated side too. Fixing a realised y can leave its noise inside the estimated gap even when the baseline is known.

For one day with both parameters and state known, y − m is a point. Under a sharp null with continuous variation it will almost surely be nonzero. This is a valid description of the gap from the mean. Treating its sign as proof of an intervention would yield false alarms even with a perfect baseline model.

## What the literature supports

- [Stan's posterior prediction guide](https://mc-stan.org/docs/stan-users-guide/posterior-prediction.html) separates uncertainty about parameters from variation in future observations. The distinction applies even in ordinary regression.
- [Brodersen et al. (2015), sections 2.3–2.4](https://kaybrodersen.github.io/publications/Brodersen_2015_AOAS.pdf#page=13) use a joint posterior predictive path conditional on pre-intervention responses and controls. CausalImpact [averages states for its centre and adds observation variation for intervals](https://github.com/google/CausalImpact/blob/0f5bf8d97cfb13321926c68b7eaeec74bb692b61/R/impact_inference.R#L55-L98) and [subtracts and sums by trajectory](https://github.com/google/CausalImpact/blob/0f5bf8d97cfb13321926c68b7eaeec74bb692b61/R/impact_inference.R#L240-L261).
- [Cattaneo, Feng and Titiunik (2021)](https://titiunik.github.io/papers/CattaneoFengTitiunik2021-JASA.pdf#page=3) separate synthetic-weight estimation error from the unseen post-treatment shock. Their conditional prediction guarantees rely on their construction and assumptions. Drawing independent Normal residuals in CausalPy does not inherit those guarantees.
- [Toward personalized inference on individual treatment effects (2023)](https://pmc.ncbi.nlm.nih.gov/articles/PMC9963662/) explains how prediction coverage can change conditional on the factual outcome. The paired experiment below applies that distinction to a forecast.

## Repeated histories and futures

Run `uv run python scripts/impact_uncertainty/study.py` from the repository root. This is a benchmark with known Gaussian laws and seeded NumPy draws. It tests statistical targets independently of the library. It neither fits CausalPy 50,000 times nor establishes calibration of its backends.

For each of 17 scenarios the script generates 50,000 independent histories and futures. Daily revenue is in thousands of pounds. The baseline is 100 and daily noise SD is 10 unless specified. The zero and +5 per day interventions share the same untreated paths. The alternative adds 5 to every treated day. A positive call means the lower endpoint of a **central 95% interval** exceeds zero. For a continuous calibrated null comparison the reference one-sided false positive rate is 2.5%. This explicit rule differs from product decision prose. A rate near 95% has Monte Carlo standard error about 0.10 percentage points.

For each row, the script checks the estimated interval against the observed gap from its **own** true baseline (mean, signal or observation). It also compares it to the realised difference of +5 per day. Bias is mean estimated total gap less planted total. Width and bias use thousands of pounds. Average gaps and interval endpoints divide by horizon, leaving coverage and sign unchanged. Total bias is identical across the candidate bands in each case.

| Scenario | Band | Own coverage % | Realised coverage % | Null positive % | +5 positive % | Bias | Width |
| --- | --- | --: | --: | --: | --: | --: | --: |
| Known mean, one day | Mean | 100.00 | 0.00 | 49.79 | 68.95 | −0.05 | 0.00 |
| Known mean, one day | Outcome | 94.82 | 94.82 | 2.58 | 7.29 | −0.05 | 39.20 |
| 10 training days, one day | Mean | 94.97 | 44.61 | 27.42 | 45.12 | −0.08 | 12.40 |
| 1,000 training days, one day | Mean | 94.85 | 4.90 | 47.51 | 66.97 | −0.08 | 1.24 |
| 1,000 training days, one day | Outcome | 94.94 | 94.94 | 2.47 | 6.92 | −0.08 | 39.22 |
| Two donors, one week | Mean | 95.04 | 38.43 | 30.33 | 78.13 | −0.26 | 27.44 |
| Two donors, one week | Outcome | 94.96 | 94.96 | 2.50 | 24.47 | −0.26 | 107.28 |
| Donors diverge, one week | Outcome | 95.01 | 95.01 | 2.49 | 17.38 | −0.21 | 132.41 |
| Random walk, one week | Signal | 94.98 | 88.34 | 5.90 | 22.02 | 0.10 | 139.14 |
| Random walk, one week | Outcome | 95.05 | 95.05 | 2.55 | 12.20 | 0.10 | 173.54 |
| Serial errors, 28 days | Outcome | 94.78 | 94.78 | 2.66 | 16.14 | 0.56 | 570.85 |
| Same paths, serial dependence ignored | Outcome | 52.20 | 52.20 | 23.95 | 59.98 | 0.56 | 207.42 |
| Unmodelled +5 baseline break, 28 days | Outcome | 35.47 | 35.47 | 64.53 | 99.64 | 139.63 | 234.67 |

The narrow interval does well on its own question. In the constant-level model with fixed daily noise, a longer history makes the mean interval **worse** at covering a missing observation. Predictive intervals fail too when the forecast misses serial dependence or a concurrent change. A large detection rate is unhelpful if false alarms are frequent. Realised coverage is identical under zero and +5 because the shared-shock treatment translates the estimate and the truth equally. The script checks this in every row.

### Time changes the question

For the known-origin walk with step SD 3 and measurement SD 10, the parameter-only interval has zero width at every horizon. Compare widths for the final day and for the running total, both in thousands of pounds.

| Horizon | Outcome on last day | Total outcome | Total realised coverage |
| --- | --: | --: | --: |
| One day | 40.93 | 40.93 | 94.94% |
| Seven days | 50.05 | 173.54 | 95.05% |
| 28 days | 73.54 | 1,053.48 | 94.75% |

Breaking the joint path into independent days leaves each day's interval intact. It cuts the 28-day total width to 314.91 and theoretical coverage to 44.21%. With no measurement noise the seven-day signal and outcome widths coincide at 139.14. With only a shared origin error of SD 3 the width is 82.32. When all uncertainty vanishes the true total is covered exactly.

### Independent numerical checks

- **Level.** With n independent pre-days and known residual SD s, simulate the exact training mean error with SD s/√n. This is also the posterior SD under a flat location prior. For H future days, one common level error contributes H²s²/n to total variance. Independent residuals contribute Hs². With H = 1 and n = 1,000 the mean band's realised coverage is 2Φ(1.96/√1001) − 1, or 4.94%. Φ is the standard Normal CDF.
- **Donors.** Two fixed donors bracket 100 with true share 0.5. Their training difference is 40 over 100 days. The estimated share error is the training mean error divided by 40, with SD 0.025. A post-period spread of 120 triples its effect on the forecast compared with a spread of 40. This Gaussian interior benchmark has no simulated weights outside the simplex. It does not model boundary weights or donor selection.
- **Random walk.** With origin variance P, step variance q and measurement variance r, pointwise variance at h is P + hq + r. For a total over H days it is H²P + qH(H+1)(2H+1)/6 + Hr. Each innovation appears in every subsequent state. With q = 9 and r = 100 the week has variance 1,960. The signal omits 700. The script separately checks origin-only, process-only and noiseless paths.
- **Serial errors.** Start the post-window residuals in their stationary distribution with lag-one correlation 0.8 and marginal SD 10. The correct total variance adds twice each lag covariance times the number of pairs at that lag. The deliberately wrong calculation uses only the diagonal on exactly the same paths.
- **Concurrent change.** The +5 break affects both potential outcomes, starting at intervention. The fitted extrapolation misses it. Better Monte Carlo precision cannot repair this identification failure.

### Why a predictive tail is not automatically the probability of benefit

For a pre-specified interval I(D), the event that y − I(D) covers y − Y₀ is exactly the event that I(D) covers Y₀. This identity transfers coverage under the same conditioning. It does not supply the law of Y₀ given both D and the observed y.

Keep the observed outcomes fixed across three simulations. Both potential outcomes are standard Normal, with correlation ρ. All three have zero **mean** effect. Only ρ = 1 is a sharp null. Restrict attention to the 4,927 observations above the population 90th percentile. The analyst sees the same gap averaging 1.75 SDs and the same interval in all three worlds.

| Correlation | Realised coverage overall | Coverage in upper tenth | True average effect in upper tenth |
| --: | --: | --: | --: |
| 0 | 95.09% | 95.19% | 1.74 SD |
| 0.8 | 95.12% | 79.44% | 0.34 SD |
| 1 | 95.16% | 75.69% | 0.00 SD |

For this joint law the conditional expected effect at y is (1 − ρ)y and its conditional SD is √(1 − ρ²). When shocks coincide, the intervention changes nothing. The top tenth still includes the top 2.5% beyond the forecast limit, so only 75% of that subgroup is covered in theory. Choosing successful campaigns after seeing revenue can badly distort interpretation. A forecast tail describes surprise under an untreated model. A probability of benefit conditional on the factual outcome needs additional causal assumptions.

## Check against today's public API

Run `uv run python scripts/impact_uncertainty/check_fits.py`. This exercises two real Bayesian fits with 80 pre-periods, eight post-periods, four chains and 600 retained draws per chain. It checks the public mean, 95% highest-density interval (HDI) and positive-gap probability for averages and totals against the same stored draws. Both models use known synthetic histories and unaffected predictors. These are individual examples, not coverage estimates.

| Model | Planted shift | Actual average gap from true untreated mean | Reported average gap and 95% HDI |
| --- | --: | --: | --- |
| Linear ITS | 0 | +0.257 | +0.472 [0.163, 0.739] |
| Synthetic control | +1 | +0.599 | +0.566 [0.357, 0.776] |

Both fits had zero divergences, maximum rank R-hat below 1.01 and minimum bulk effective sample size above 650. A rerun gave a synthetic-control upper endpoint of 0.769 instead of 0.776. The check compares each summary with its own draws. The null ITS example gave P(gap > 0) = 0.999 despite zero treatment effect. This describes a positive deviation from the fitted trend. Calling it the probability that the intervention worked would be misleading. The fits exercise only the existing summary path. [#1556](https://github.com/pymc-labs/CausalPy/issues/1556) tracks repeated fitted coverage checks before changing defaults.
