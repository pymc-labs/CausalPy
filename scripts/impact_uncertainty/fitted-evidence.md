# Fitted regression forecasts and counterfactual gap coverage

This study accompanies [#1556](https://github.com/pymc-labs/CausalPy/issues/1556) and the [uncertainty decision record](https://github.com/pymc-labs/CausalPy/pull/1559). It uses actual Bayesian regression interrupted time series (ITS) and synthetic-control fits. It measures the two forecasts already available through the public model API. The public effect summary still reports the gap from the expected baseline. The study is based on CausalPy 1.0.0rc2 at [d2350e30](https://github.com/pymc-labs/CausalPy/tree/d2350e30).

Across the four correctly specified designs, the predictive intervals covered the realised eight-day difference 94.2–95.0% of the time. For long training histories, the mean intervals covered the gap from the true expected baseline 95.0% in ITS and 94.0% in synthetic control. When evaluated against the realised gap, their coverage was 67.0% and 36.3%, respectively. These figures support using different intervals for the two targets. They apply to the simulated designs below.

## Design

Each case uses 100 independent training histories and eight future periods. For every history we fit once, then compare the same fitted forecast distribution with 64 simulated futures, including the one in the experiment's input data. Training noise has marginal standard deviation 1. We score a null shift and an increase of 0.65 units per day, using the same histories and shocks. CausalPy receives the first simulated future's observed outcomes in the experiment frame and uses the pre-treatment outcomes to fit. The other simulated futures can reuse that fitted forecast because the post-treatment predictors are fixed and the observed post-treatment outcomes do not enter either fit.

| Cases | Pre-period days | Untreated data and fit |
| --- | --- | --- |
| ITS short and long | 24 and 120 | A linear trend and independent Gaussian noise. The regression extrapolates the fixed post-treatment trend. |
| ITS serial | 120 | The same trend with stationary AR(1) noise at lag-one correlation 0.8. The reference conditional mean includes the last pre-period residual propagated forward. The fitted likelihood assumes independent noise. |
| ITS break | 120 | The untreated trend increases by 1 unit at intervention. The fitted extrapolation misses the increase. |
| SC short and long | 24 and 120 | The true baseline is a fixed, interior convex combination of two unaffected donors with independent Gaussian noise. The fit estimates the weights on the simplex. |
| SC serial | 120 | The same donor design with AR(1) noise at 0.8. The fitted likelihood assumes independent noise. |
| SC poor donors | 120 | Donors miss a treated-only cycle in the pre-period. Both donors shift down by 1.5 units at intervention while the untreated baseline continues on its own trajectory. Together the missed cycle and donor shift violate a stable relationship between the treated unit and its donors. |

The native models supply response-scale `mu` and `y_hat` through `model.predict()`. For each fit the runner verifies that `mu` matches the stored forecast and that the existing `effect_summary()` agrees with its observed-minus-`mu` draws for average and cumulative means, 95% highest-density intervals (HDIs) and positive-gap fractions. For both forecast arrays it calculates 95% HDIs for the final day and for the total over eight days. The total is formed inside each draw before taking bounds. Positive calls use a lower gap endpoint above zero. For a symmetric calibrated central 95% interval the reference is a 2.5% positive rate under a continuous sharp null. An HDI need not divide its excluded probability equally across tails. These calls do not use the package's decision prose.

## How to read the rates

If a forecast band is `[L, U]` and the observed value is `y`, its gap band is `[y − U, y − L]`. Checking whether the band contains `y − b` is therefore equivalent to checking whether the forecast band contains `b`. The runner scores the public forecast arrays this way. It does not add a predictive effect summary, simulate substitute model draws or treat an HDI as a universal test of benefit.

The mean band targets the gap from the true conditional untreated mean. The outcome band targets the gap from the missing untreated observation or total. In the shared-shock design the realised effect is exactly the planted shift, including a sharp null at zero. In the independent-shock comparison both potential outcomes have the same conditional marginal noise law but distinct innovations. The observed future and forecast are identical in both comparisons. Adding a deterministic treatment shift translates both the gap and its truth, so coverage and bias are the same at zero and +0.65. The percentage of positive calls can change.

For each fitted history the 64 futures share its parameters and forecast band. Reported Monte Carlo standard errors (MCSEs) use histories as independent units. The selected-outcome rate pools successes and trials for futures whose observed post-window mean exceeds its true conditional 90th percentile given the training history. Selection always uses the entire observed window, including when the coverage calculation scores only the final day. Its MCSE uses the ratio's linearised contribution from each independent history. This subgroup uses the known simulator threshold to isolate selection. It is separate from unselected repeated-path coverage.

A Monte Carlo error reported as zero at an empirical boundary reflects the observed histories. It does not establish a zero underlying event probability. If none of 100 independent histories has even one event in its 64 unselected futures, the one-sided 95% upper bound for the probability of any such event in a new history is about 3%.

## Results over eight days

Estimates are shown ± one MCSE. Width and bias use total outcome units. Rates and their MCSEs use percentage points. Gap bias compares the posterior centre with the realised effect under shared shocks. The same pattern holds for the expected-gap bias because the future shocks average to zero across repeated histories and paths, up to Monte Carlo error. Both biases and final-day results are in the CSV. The two positive-call columns use all simulated futures with shared shocks.

| Case | Band | Width | Gap bias | Matched coverage % | Realised coverage % | Null positive % | +0.65/day positive % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ITS short | mean | 14.76 ± 0.21 | +0.13 ± 0.37 | 94.0 ± 2.4 | 88.2 ± 1.8 | 6.3 ± 1.4 | 33.8 ± 3.1 |
| ITS short | outcome | 18.65 ± 0.26 | +0.12 ± 0.37 | 94.2 ± 1.4 | 94.2 ± 1.4 | 2.9 ± 0.9 | 20.3 ± 2.6 |
| ITS long | mean | 6.20 ± 0.03 | -0.24 ± 0.16 | 95.0 ± 2.2 | 67.0 ± 1.0 | 14.7 ± 1.1 | 72.3 ± 1.8 |
| ITS long | outcome | 12.60 ± 0.07 | -0.24 ± 0.16 | 95.0 ± 0.5 | 95.0 ± 0.5 | 1.8 ± 0.2 | 34.1 ± 1.8 |
| ITS serial | mean | 5.96 ± 0.08 | -0.62 ± 0.53 | 39.0 ± 4.9 | 29.6 ± 1.2 | 32.0 ± 2.8 | 58.1 ± 3.0 |
| ITS serial | outcome | 12.04 ± 0.15 | -0.61 ± 0.53 | 57.5 ± 1.7 | 57.5 ± 1.7 | 19.2 ± 2.1 | 43.2 ± 3.0 |
| ITS break | mean | 6.41 ± 0.04 | +8.00 ± 0.18 | 0.0 ± 0.0 | 7.4 ± 0.9 | 92.5 ± 0.9 | 99.9 ± 0.1 |
| ITS break | outcome | 13.01 ± 0.09 | +7.99 ± 0.18 | 32.9 ± 2.0 | 32.9 ± 2.0 | 67.1 ± 2.0 | 97.2 ± 0.5 |
| SC short | mean | 6.61 ± 0.10 | -0.06 ± 0.17 | 96.0 ± 2.0 | 67.9 ± 1.2 | 16.0 ± 1.5 | 71.0 ± 1.9 |
| SC short | outcome | 13.44 ± 0.21 | -0.07 ± 0.17 | 94.8 ± 0.6 | 94.8 ± 0.6 | 2.7 ± 0.5 | 32.6 ± 2.3 |
| SC long | mean | 2.80 ± 0.02 | +0.21 ± 0.08 | 94.0 ± 2.4 | 36.3 ± 0.7 | 34.3 ± 1.2 | 91.8 ± 0.5 |
| SC long | outcome | 11.52 ± 0.08 | +0.21 ± 0.08 | 94.9 ± 0.3 | 94.9 ± 0.3 | 3.1 ± 0.3 | 45.2 ± 1.4 |
| SC serial | mean | 2.64 ± 0.03 | +0.51 ± 0.33 | 34.0 ± 4.8 | 17.1 ± 0.7 | 44.7 ± 2.2 | 76.1 ± 1.8 |
| SC serial | outcome | 10.88 ± 0.14 | +0.50 ± 0.33 | 61.8 ± 1.4 | 61.8 ± 1.4 | 21.6 ± 1.8 | 51.6 ± 2.2 |
| SC poor donors | mean | 5.65 ± 0.03 | +26.93 ± 0.07 | 0.0 ± 0.0 | 0.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| SC poor donors | outcome | 23.25 ± 0.11 | +26.91 ± 0.07 | 0.0 ± 0.0 | 0.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |

### Outcome coverage after selecting high observed windows

For the predictive outcome band, the independent-shock column uses a different untreated outcome on the same simulated history and leaves the observed series, interval and selection unchanged.

| Case | Selected futures | Shared overall % | Shared selected % | Independent overall % | Independent selected % |
| --- | --- | --- | --- | --- | --- |
| ITS short | 635 | 94.2 ± 1.4 | 88.2 ± 2.5 | 93.9 ± 1.4 | 93.4 ± 1.7 |
| ITS long | 668 | 95.0 ± 0.5 | 82.3 ± 2.3 | 95.0 ± 0.5 | 96.0 ± 0.8 |
| ITS serial | 693 | 57.5 ± 1.7 | 35.2 ± 4.7 | 57.2 ± 1.8 | 55.3 ± 2.6 |
| ITS break | 649 | 32.9 ± 2.0 | 0.0 ± 0.0 | 32.7 ± 1.9 | 31.1 ± 2.3 |
| SC short | 658 | 94.8 ± 0.6 | 76.9 ± 3.7 | 95.0 ± 0.6 | 95.0 ± 1.0 |
| SC long | 649 | 94.9 ± 0.3 | 69.8 ± 2.7 | 94.7 ± 0.4 | 94.6 ± 0.9 |
| SC serial | 642 | 61.8 ± 1.4 | 14.2 ± 3.2 | 61.6 ± 1.3 | 62.5 ± 2.0 |
| SC poor donors | 675 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |

### What failed

- **Serial dependence.** The fitted models assume independent residuals. With true lag-one correlation of 0.8, predictive coverage of the eight-day total fell to 57.5% for ITS and 61.8% for synthetic control. Their positive-call rates under the sharp null rose to 19.2% and 21.6%. The final-day figures in the CSV describe a separate pointwise check.
- **A missed baseline shift or invalid donors.** A +1 concurrent untreated break produced about +8 units of bias in the eight-day ITS gap. The predictive interval covered the realised gap 32.9% of the time. In the synthetic-control failure case the predictive interval was about twice as wide as in the well-specified long case, yet it covered none of the 6,400 realised gaps. These are failures of the untreated forecast in the chosen data designs.
- **Selection using the observed outcomes.** In long-history synthetic control, predictive coverage with shared shocks was 94.9% overall and 69.8% when selecting large observed windows. Under independent shocks it was 94.7% overall and 94.6% after the same selection. The selected group uses the same forecasts and observed outcomes. Conditioning on that group requires assumptions about the two potential outcomes jointly.

The study checks the proposed predictive target for these fitted regression backends. The widened interval does not in itself help when the forecast misses persistence or a concurrent baseline change. The sign and detection rates describe the selected comparison in each scenario and do not establish a general probability of benefit.

### Fit diagnostics and runtime

The run completed 800 fits in 41.2 minutes on the recorded macOS arm64 host using 4 outer workers. Median time per fit was 11.8 seconds including forecasts and diagnostics. A total of 800 fits met the diagnostic gates. The estimates in the all-fit sensitivity table coincide with the diagnostics-passing estimates at reported precision.

| Case | Eligible / attempted | Mean pre-period R² | Divergences | Max R-hat | Min bulk ESS | Min tail ESS |
| --- | --- | --- | --- | --- | --- | --- |
| ITS short | 100 / 100 | 0.434 | 0 | 1.0036 | 3220 | 2213 |
| ITS long | 100 / 100 | 0.448 | 0 | 1.0053 | 4530 | 2403 |
| ITS serial | 100 / 100 | 0.462 | 0 | 1.0054 | 4473 | 2375 |
| ITS break | 100 / 100 | 0.418 | 0 | 1.0048 | 4576 | 2635 |
| SC short | 100 / 100 | 0.458 | 0 | 1.0058 | 2551 | 2123 |
| SC long | 100 / 100 | 0.444 | 0 | 1.0057 | 3243 | 2165 |
| SC serial | 100 / 100 | 0.475 | 0 | 1.0054 | 3297 | 2244 |
| SC poor donors | 100 / 100 | 0.163 | 0 | 1.0049 | 3128 | 2233 |

## Reproduce the study

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python -m scripts.impact_uncertainty --repeats 100 --futures 64 --workers 4 --output .scratch/fitted-results-rerun
uv run python -m pytest causalpy/tests/test_fitted_impact_uncertainty_study.py --no-cov
uv run python -m pytest causalpy/tests/test_fitted_impact_uncertainty_study.py -m 'correctness and nightly' --no-cov
```

The rerun writes under `.scratch/` so the reference artifacts stay intact. The reference run records all attempted histories in [diagnostics.csv](fitted-results/diagnostics.csv). [metrics.csv](fitted-results/metrics.csv) uses fits with zero divergences, maximum rank R-hat below 1.01 and minimum bulk and tail effective sample sizes of at least 400 for each coefficient and noise parameter. [metrics-all.csv](fitted-results/metrics-all.csv) includes every attempt as a sensitivity comparison. The runner supplies a fixed seed and leaves sampling at PyMC defaults. On this host the default was four chains of 1,000 warm-up draws and 1,000 retained draws per fit. [run.json](fitted-results/run.json) records the seed, run settings, platform and wall time. Different numerical libraries can produce slightly different draws at the same seed.

The deterministic tests exercise coverage targets, selection, history-level Monte Carlo errors and trajectory dependence. The nightly correctness tests fit both designs through the public API. This study leaves state-space forecasting, percentage gaps and production defaults to their respective issues.
