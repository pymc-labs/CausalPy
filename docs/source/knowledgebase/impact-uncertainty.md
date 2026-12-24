(impact-uncertainty)=

# Understanding uncertainty in causal impact estimates

A campaign launches on Monday. Revenue is £110,000, and you know that Mondays like this one typically bring in £100,000 without a campaign. You were £10,000 above that baseline. But if untreated Mondays commonly bring in anywhere from £80,000 to £120,000, the same result could be £10,000 below or £30,000 above what this particular Monday would have brought in. Even an unlimited history could give you the expected revenue without telling you exactly what would have happened that day.

:::{figure} ../_static/uncertainty/observed-and-untreated-outcomes.svg
:name: fig-impact-uncertainty-monday
:alt: The observed revenue is fixed at 110 thousand pounds. Subtracting a known baseline of 100 gives a gap of 10. Subtracting the endpoints of the untreated predictive interval of 80 to 120 gives a gap interval of minus 10 to plus 30.

The same observation and untreated forecast centre give two different comparisons. The central 95% predictive interval allows a range of untreated outcomes around the known baseline. Its endpoints reverse when subtracted from the observation.
:::

Start with {ref}`which comparison to report <impact-uncertainty-choice>` or look up {ref}`what your experiment reports <impact-uncertainty-designs>`. To see why the choice matters, compare {ref}`the intervals from 800 fitted models <impact-uncertainty-fitted>`.

## What are you subtracting from Monday's revenue?

Use the two {term}`potential outcomes` to name the missing quantity. The £110,000 is Monday's revenue with the campaign. The {term}`counterfactual` is Monday's revenue without it, which we cannot observe. To forecast that revenue, use the history before the campaign and any specified control or covariate paths that the campaign could not affect. Call that information $D$. Each forecast draw can describe a different feature of the same untreated model.

| Question | Quantity | What can vary across draws |
| --- | --- | --- |
| How far above the expected baseline was Monday? | **Mean gap** $y - m$ | The estimated mean $m$ can vary with the model parameters. For a given parameter draw and $D$, average over the forecast-origin state, future innovations and observation noise. |
| How far above a possible underlying trend was Monday? | **Signal gap** $y - S$ | $S$ is expected revenue given a sampled state path. It retains uncertainty about the state at the forecast origin and changes to that state in the future. It averages over measurement noise on the untreated side. |
| How far above a possible untreated Monday was the observation? | **Predictive gap** $y - Y(0)$ | The simulated untreated observation includes whatever residual variation the forecast models, including observation noise where present. |
| How does the model say the campaign changes expected revenue? | **Expected-response contrast** $\mu_1 - \mu_0$ | Compute both expectations under the same fitted parameters and hold other inputs fixed as appropriate for the design. A coefficient, slope change or threshold contrast can also quantify a structural effect. |

For the first three rows, the observed revenue $y$ stays fixed. If each forecast uses the same observation law, response units, history and covariate scenario, the **average signed gap in pounds** is the same up to simulation error. For each parameter draw, averaging possible untreated revenues over measurement noise gives the signal on a particular state path. Averaging that signal over possible state paths gives the expected baseline. Averaging signed gaps gives the same result as subtracting the average baseline from Monday’s observed revenue. In a nonlinear model, evaluating the mean at the average parameter values can give a different answer from averaging the draw-wise means.

A paired expected-response contrast answers a separate question. For example, a {doc}`segmented model <../notebooks/piecewise-interrupted-time-series-pymc>` can fit the full campaign series and estimate the change in level and slope. Evaluate the fitted response with the campaign terms active and with those terms set to zero, using the **same** coefficient draw for both predictions. Independently simulating daily revenue on either side would add day-to-day variation to a contrast about the expected response. A paired contrast can be appropriate when the study design and model support both scenarios. {cite:p}`brodersen2015inferring` use a joint predictive path for the missing outcome in a pre-period forecast instead. See the [Stan guide to posterior prediction](https://mc-stan.org/docs/stan-users-guide/posterior-prediction.html) for the distinction between uncertainty in parameters and variability in future observations.

## A forecast tail measures surprise under the untreated model

Suppose holiday demand raised Monday's revenue in both worlds. If the campaign did nothing and both worlds had the same demand shock, the untreated revenue would also have been £110,000. If demand in the two worlds varied independently, a strong treated Monday would give us little information about untreated revenue. The two assumptions can produce the same distribution of observed treated outcomes and the same forecast based on $D$, with different implications for that particular Monday.

A model that forecasts $Y(0)$ from $D$ can tell you the share of its untreated forecasts below £110,000. To turn that into a probability of benefit *conditional on the observed £110,000*, you need a defensible joint model for $Y(0)$ and $Y(1)$ given $D$. The observed and missing outcomes could share shocks. A forecast based on $D$ alone leaves their relationship unspecified. {cite:p}`chernozhukov2023personalized` discuss this distinction for individual treatment effects.

In one benchmark, treated and untreated outcomes had the same marginal Normal distribution. If the shocks were independent, a nominal 95% prediction interval still covered about 95% of realised differences among outcomes in the highest tenth. If the outcomes shared the entire shock, the campaign had zero realised effect in every case and coverage in that same subgroup was about 76%. Both cases had about 95% coverage before selecting the highest tenth. This is why picking campaigns to report because they had unusually strong observed results can change the interpretation of a nominal interval. The [reproducible benchmark](https://github.com/pymc-labs/CausalPy/blob/c27a7de3e9bfd3df81ad4241bde51ea1a0aac2e2/scripts/impact_uncertainty/evidence.md#why-a-predictive-tail-is-not-automatically-the-probability-of-benefit) holds the marginal outcome and forecast distributions fixed.

Neither kind of interval tests all assumptions needed to attribute a gap to the campaign. In a forecast design, you need a credible untreated relationship over the evaluation window, with no unaccounted change at launch, no anticipation and no campaign effects on the controls you condition on. In {term}`synthetic control`, even precisely estimated donor weights leave the treated unit open to a shock its donors do not explain. {cite:p}`cattaneo2021prediction` distinguish weight estimation uncertainty from out-of-sample prediction error and develop intervals with guarantees under their own conditions. The CausalPy weights and likelihood alone do not confer those guarantees.

## A week's uncertainty depends on the whole path

Imagine that campaign revenue fluctuates because the underlying level evolves and each observed day also varies around that level. In a random walk with a known starting level, let $q$ be the variance of each independent daily change in the level and $r$ the variance of each independent measurement error. By day $h$ the outcome variance is $hq+r$. The signal's variance is $hq$. The untreated conditional mean is fixed at the starting level throughout, even though neither a future state nor a future observation is fixed.

When you sum $H$ days, the first change in the level appears in all $H$ days. The second appears in $H-1$ days, and so on. Measurement errors appear once each. The untreated total therefore has variance

$$
q\sum_{j=1}^{H} j^2 + Hr.
$$

If the starting level is also uncertain and its error is independent of future innovations, its variance contributes another $H^2\,\mathrm{Var}(\text{starting level})$. Shared regression coefficients or donor weights likewise create dependence across days. Shared factors can create dependence across markets.

:::{figure} ../_static/uncertainty/cumulative-random-walk.svg
:name: fig-impact-uncertainty-random-walk
:alt: Two central 95 percent intervals for cumulative forecast deviations start together. The band from coherent random-walk paths widens much faster than the band calculated by treating the daily marginals as independent.

The two calculations use the same daily forecasts and central 95% intervals. Coherent paths carry each change in the revenue level into subsequent days. When those links are broken, the interval for total revenue is much narrower.
:::

With £3,000 of daily process standard deviation and £10,000 of measurement standard deviation, the correct 28-day interval for total revenue is about £1,053,000 wide. Treating the daily forecasts as independent gives an interval about £315,000 wide. That narrower interval has about 44% coverage under the random walk, despite its nominal 95% label.

Sum the gap within each aligned draw, then take interval bounds across the totals. For an average, take each draw’s mean over the same dates. Use one path for the entire forecast, including any slices for the during-campaign and after-campaign windows. Keep the same simulated market shocks across units when the model relates them. Separate daily intervals, even if each has 95% mass, give neither the interval for the total nor a 95% band for the entire path.

## How often does the interval contain the right answer?

In a simulation we know both the expected baseline and the untreated outcome. We can repeat the experiment, calculate an interval each time and count how often it contains the quantity we care about. That proportion is **coverage**. We can score the same interval twice, once against the gap from the true mean and once against the realised effect. Good coverage for one question can coexist with poor coverage for the other.

### When we know the forecast model

The [simulation study](https://github.com/pymc-labs/CausalPy/blob/c27a7de3e9bfd3df81ad4241bde51ea1a0aac2e2/scripts/impact_uncertainty/evidence.md) draws 50,000 sets of histories and futures per scenario from known Gaussian laws. It checks **central 95% intervals** against each interval's own target and against the realised difference. In the additive scenarios the campaign adds either zero or £5,000 per day to the same untreated path. The realised difference then equals the planted shift, while the observed gap from the true mean can include a random shock.

| Scenario | Interval target | Coverage of its target | Coverage of realised difference |
| --- | --- | --: | --: |
| One day after 1,000 training days | Gap from the expected baseline | 94.85% | 4.90% |
| Same histories and futures | Gap from the untreated observation | 94.94% | 94.94% |
| 28 days with serially correlated residuals | Predictive gap using coherent paths | 94.78% | 94.78% |
| Same paths with correlation dropped from the interval calculation | Predictive gap assuming independent days | 52.20% | 52.20% |
| 28 days with an untreated baseline break missed by the forecast | Predictive gap | 35.47% | 35.47% |

More history makes the expected baseline more precise while leaving the variability of an untreated day. The serial-error example shows how incorrect aggregation loses coverage even under the right marginal forecasts. The missed-break example shows why allowing residual variation gives no protection against a large systematic forecast error.

(impact-uncertainty-fitted)=

### What happens when CausalPy fits the model?

Imagine running the campaign for eight days. In the first comparison, the campaign adds either zero or 0.65 outcome units per day. The same daily shocks affect revenue with and without the campaign. The realised effect for the eight days is therefore either zero or 5.2 units. Even when the effect is zero, the observed total can differ from the expected baseline.

We fitted 800 Bayesian CausalPy models across eight scenarios. Each scenario used 100 independent training histories. For each fitted model we simulated 64 possible futures with the same predictors. We summed the eight days within each forecast draw, then computed a **95% highest-density interval** ({term}`HDI`) for each type of gap. We checked the mean gaps against CausalPy's effect summaries. To evaluate predictive coverage, we used the observation draws from `model.predict()`. The two intervals use the same fit.

In the first four scenarios, the models correctly describe the untreated trend or donor relationship and daily errors are independent. Each percentage is the fraction of intervals that contained the target named in the column.

| Design and training history | Mean gap HDI covers true mean gap | Mean gap HDI covers realised effect | Predictive gap HDI covers realised effect |
| --- | --: | --: | --: |
| Interrupted time series (ITS), 24 days | 94.0% | 88.2% | 94.2% |
| ITS, 120 days | 95.0% | 67.0% | 95.0% |
| Synthetic control, 24 days | 96.0% | 67.9% | 94.8% |
| Synthetic control, 120 days | 94.0% | 36.3% | 94.9% |

**Read the last row across.** With 120 days of history, the model estimates the donor weights precisely. The interval for the gap from the expected baseline covers that gap 94.0% of the time. Those same narrow intervals contain the realised effect only 36.3% of the time. Allowing for the treated market's remaining variation around its synthetic control raises coverage of the realised effect to 94.9%. More history can teach us the weights without telling us which shocks hit the market during the campaign.

The other four scenarios show where a predictive interval can fail, even though all 800 fits passed the sampling diagnostics.

- **Persistent errors.** When consecutive daily errors had correlation 0.8 but the fitted models assumed independence, coverage of the realised total fell to 57.5% for ITS and 61.8% for synthetic control. Several unusually good days in a row were much more common than the models allowed.
- **A change at launch.** An unrelated increase of one unit per day in the untreated baseline led ITS to overestimate the campaign's total effect by about eight units on average. Predictive coverage fell to 32.9%.
- **Unreliable donors.** The donors missed a cycle in the treated market and both fell at launch for reasons unrelated to treatment. The predictive intervals were about twice as wide as in the stable 120-day case, yet none of the 6,400 simulated futures had its realised effect inside the interval. This deliberately severe example combines two failures of the donor relationship.

**What if we only look at high-revenue campaigns?** In the 120-day synthetic control scenario we selected observed eight-day totals above the simulator’s true conditional 90th percentile for each history. With shocks shared across the two worlds, coverage of the realised effect fell from 94.9% overall to 69.8% in the selected windows. When we kept the observations, forecasts and selected windows identical but drew independent shocks for the missing untreated outcomes, coverage went from 94.7% to 94.6%. The observed revenue alone cannot tell us how much of the shock the two worlds share.

Before using a forecast for a campaign, try predicting untreated windows of the same length earlier in the series. The {doc}`placebo analysis <../notebooks/interrupted-time-series-placebo-in-time-analysis>` illustrates how to choose those windows and summarise stored gaps. To check predictive coverage of the **total**, you also need observation-level forecast paths for each window. Sum within each path and check how often the observed total lies inside the resulting interval. Look for errors that persist across days. Even excellent historical performance cannot rule out a new shock at launch or a campaign that also affected the donors.

The [fitted study and reproducible results](https://github.com/pymc-labs/CausalPy/blob/6e407f2d3ea450bfff56c59f75b1ed459348e702/scripts/impact_uncertainty/fitted-evidence.md) report Monte Carlo uncertainty, bias, interval widths and sign errors. The 64 futures for a given fit share a training history. The uncertainty calculations use the 100 independent histories per scenario. These rates describe the simulated settings, so small differences around 95% should carry little weight when choosing a model.

## How to report the gap

State what the observed revenue is compared with, what the draws condition on and which interval you used. A Bayesian {term}`credible interval` for the baseline or structural parameter and a {term}`predictive interval` for an observation can both use the highest-density construction. The distributions they summarize differ. CausalPy's Bayesian time-series summaries normally use the highest-density interval (HDI) at `1 - alpha`, and plot intervals can use another mass. Refer to {doc}`reporting_statistics` for the exact columns, including legacy tail-derived scores, and the {doc}`reporting example <../notebooks/reporting-demo>` for using the forecast gaps in a report.

- **Sign and practical thresholds.** “The observed total exceeded 92% of untreated forecasts by more than £35,000” names the draws and the comparison. With a £5,000 per day hurdle, £35,000 is the corresponding hurdle for a seven-day total. On either scale, a draw can be above the positive threshold, below the negative threshold, or within the closed interval between the two. These probabilities should use the same trajectory and units as the interval. With discrete outcomes or a known baseline, exact ties can matter. A tail-derived score does not give the probability of a nonzero causal effect.
- **Relative lift.** At £110,000 observed revenue and a £100,000 expected baseline, lift relative to the mean is 10%. If £80,000 and £120,000 are equally likely baselines, the two lifts are 37.5% and −8.33%, averaging 14.58%. Even with matching absolute-gap centres, ratio averages can differ. Say whether you divide after averaging or average a draw-wise ratio, and whether the denominator is the sum or mean over the window. On scales where the denominator can approach zero or change sign, retain absolute results and withhold a relative interpretation unless the denominator has a meaningful policy. Today's Bayesian summary uses draw-wise ratios for the aggregate baseline with a small numerical offset. It does not establish that the denominator is a meaningful scale. Use `relative=False` where needed.
- **Persistence.** An average gap after the campaign ends can differ from the average during it. A positive tail after an intervention is evidence about that gap's direction. A claim that a decrease persisted requires evidence of a continuing decrease. A percentage based on a near-zero during-campaign gap can be unstable. See the {doc}`post-intervention example <../notebooks/interrupted-time-series-post-intervention-analysis>`.
- **Sensitivity.** Keep the comparison, conditioning inputs and aggregation consistent between the main analysis and historical {doc}`placebo windows <../notebooks/interrupted-time-series-placebo-in-time-analysis>`. For a calibration that uses within-window uncertainty, changing the uncertainty target changes what is calibrated. A narrow within-model interval can coexist with a wide range of estimates under other credible assumptions.

(impact-uncertainty-designs)=

## What CausalPy reports today

The table describes the shipped calculations. The final column indicates how to interpret them or which alternative question calls for a different comparison. An alternative can require a model that CausalPy does not currently expose through the same interface. The {doc}`prediction-contract` describes the backend variable names and capabilities.

| Design | Default effect calculation or available estimate | How to interpret it and where the alternatives differ |
| --- | --- | --- |
| {doc}`Interrupted time series <../notebooks/interrupted-time-series-pymc>`, including {doc}`comparative ITS <../notebooks/interrupted-time-series-comparative-pymc>` | Observed outcome minus the adapter forecast. Regression-based fits use expected-response draws. The state-space exceptions are described below. | Use a mean gap to describe deviation from the expected baseline. A predictive gap needs a validated joint untreated trajectory conditional on the pre-period and specified covariate paths. |
| {doc}`Synthetic control <../notebooks/synthetic-control-pymc>` | Observed outcome minus the weighted donor outcome for each weight draw. | The post-period donor paths are given. The band reflects weight uncertainty. A treated-outcome prediction also needs a law for deviations from the synthetic control. Check donor support, pre-period fit and spillovers. |
| {doc}`UpDownGeoLift <../notebooks/up-down-control-geolift-pymc>` | Per-market synthetic-control gaps, with joint signed arm totals and equal-tailed intervals in arm summaries. | Keep the shared weight draws. Joint predictive totals would also need a model for residual dependence across markets. |
| {doc}`Piecewise ITS <../notebooks/piecewise-interrupted-time-series-pymc>` | Paired fitted and zero-interruption means from a single full-series fit. | These are level or slope effects under the segmented specification. Separate observation bands can diagnose fit. |
| {doc}`Difference-in-differences <../notebooks/difference-in-differences-pymc>` | Group-by-post interaction coefficient. | Parallel trends and the model specification support the effect interpretation. On a non-identity link, respect the coefficient scale. An outcome interval serves a different purpose. |
| {doc}`Staggered difference-in-differences <../notebooks/staggered-difference-in-differences-pymc>` | Fit untreated rows, then aggregate observed-minus-imputed-mean gaps by cohort and event time. | Preserve untreated eligibility and aggregation weights. Simulating individual outcomes would also require the dependence used for group aggregates. |
| {doc}`Synthetic difference-in-differences <../notebooks/synthetic-difference-in-differences-pymc>` | Pooled scalar `tau_posterior` adjusts for the weighted pre-gap. The time-series summary describes the selected unit's unadjusted gaps. | The scalar and path answer different questions. Weight draws alone do not specify an outcome-predictive law. |
| {doc}`Panel regression <../notebooks/panel-fixed-effects>` | Coefficient estimates and separate fitted outcome trajectories. | Preserve the transformed scale for demeaned fits. Predictive trajectory diagnostics are separate from coefficient uncertainty. No unified effect summary. |
| {doc}`PrePostNEGD <../notebooks/ancova-pymc>` | Adjusted group coefficient at common pretest values. | Adjustment and its specification determine comparability. A band for a future outcome does not describe uncertainty in the adjusted coefficient. |
| {doc}`Regression discontinuity <../notebooks/regression-discontinuity-pymc>` | Paired difference of fitted means just above and below the cutoff. | Local continuity supports interpretation of the jump. Preserve covariance between the two fitted curves. |
| {doc}`Regression kink <../notebooks/regression-kink-pymc>` | Paired change in local finite-difference slopes. | The contrast describes the fitted response slopes at the threshold. |
| {doc}`Instrumental variables <../notebooks/instrumental-variables-pymc>` | Structural treatment coefficient and OLS/2SLS references. | Under the IV assumptions, a binary treatment supports a {term}`LATE` for compliers induced by the instrument. A continuous treatment calls for a structural IV interpretation. The model offers coefficient summaries without a unified outcome plot or effect summary. |
| {doc}`Inverse propensity weighting <../notebooks/inverse-propensity-pymc>` | Weighted potential-outcome means and contrasts, holding measured outcomes fixed. | Propensity draws vary weights. Report the population represented by the weights and examine balance and overlap. No unified effect summary. |
| {doc}`Interactive fixed effects <../notebooks/interactive-fixed-effects-pymc>` | Reconstructed untreated means and observed gaps from fitted intercepts, loadings and factors. | Keep shared factor uncertainty. No treated predictive path or unified effect summary. |
| {doc}`Augmented synthetic control <../notebooks/augmented-synthetic-control-pymc>` | Weighted donor path plus a prognostic correction for pre-period imbalance. | Keep matched weight and correction draws. No unified plotting, export or effect-summary API. |

For point-only backends, a point prediction carries no posterior draws. Existing time-series t intervals, where available, use dispersion of gaps across periods under their assumptions. They are not forecast prediction intervals. Coefficient-based effects use the uncertainty implementation for their design.

### State-space models and the meaning of `mu`

In native `StateSpaceTimeSeries`, the current `mu` and `y_hat` slots contain the same simulated observation path. Its in-sample path uses smoothing, whereas its out-of-sample path forecasts forward from pre-period observations. Older plots or summaries that describe this path as an integrated mean should be read as results from a legacy simulated path. The {doc}`comparison with CausalImpact <../notebooks/interrupted-time-series-causalpy-vs-causalimpact>` illustrates a native state-space fit. When comparing packages or models, check what their intervals summarize as well as how each models the baseline. The optional `PyMCForecastModel` wrapper can receive a response-scale expectation **conditional on a sampled state trajectory**, as in the {doc}`COVID-19 mortality example <../notebooks/interrupted-time-series-covid>`. Such a signal can retain future process variation while having averaged out measurement error. The model's conditioning set gives a variable called `mu` its meaning. If observation is deterministic given the state, signal and observation can legitimately coincide.

### Reproduce the current regression ITS summary

Here is a seven-day version of the campaign. Simulate 84 pre-campaign days around £100,000 and use an illustrative observed post-campaign week that starts at £110,000. An intercept-only model serves as a simple baseline for this independent daily-noise example. The priors allow a baseline around £100,000 and residual variation on the order of £10,000 per day. A real campaign analysis needs to justify using a constant level, or model trends, seasonality and other features that matter for the forecast.

```python
import causalpy as cp
import numpy as np
import pandas as pd
from pymc_extras.prior import Prior

rng = np.random.default_rng(1555)
pre_revenue = rng.normal(100, 10, size=84)
campaign_revenue = [110, 106, 96, 119, 104, 101, 111]
dates = pd.date_range("2025-01-06", periods=91, freq="D")
data = pd.DataFrame(
    {"revenue": np.concatenate([pre_revenue, campaign_revenue])}, index=dates
)

if __name__ == "__main__":
    priors = {
        "beta": Prior("Normal", mu=100, sigma=25, dims=("treated_units", "coeffs")),
        "y_hat": Prior(
            "Normal",
            sigma=Prior("HalfNormal", sigma=15, dims="treated_units"),
            dims=("obs_ind", "treated_units"),
        ),
    }
    result = cp.InterruptedTimeSeries(
        data,
        treatment_time=dates[84],
        formula="revenue ~ 1",
        model=cp.pymc_models.LinearRegression(priors=priors, sample_kwargs={"random_seed": 1555}),
    ).fit()
    summary = result.effect_summary(alpha=0.05, relative=False)
    print(summary.table[["mean", "hdi_lower", "hdi_upper", "p_gt_0"]])
```

This table describes average and cumulative observed revenue gaps from the fitted **expected** untreated baseline. For example, `p_gt_0` in the average row is the fraction of draws whose expected daily baseline is lower than the observed weekly average. `result.result.impact_post` contains the individual gap paths behind it. For a reproducible record, keep the CausalPy version, model and other inputs, time window, conditioning group and exact draws. The same calls with `group="prior"`, where supported and sampled, describe plausibility under the prior. They have not learned from the pre-campaign outcomes.

(impact-uncertainty-choice)=

## Which comparison should I report?

- **“How far above the usual level were we?”** Report the observed gap from the expected baseline. Name the trend or donor model that defines “usual”.
- **“What might we have earned over those same days without the campaign?”** Use a predictive interval for the untreated total when the model supports credible joint forecasts. Subtract each simulated total from the observed total to describe the gap. If your model only estimates the mean, report that limitation.
- **“How did the campaign change expected revenue?”** Use a design that estimates both expected responses or their contrast. For example, a segmented regression can estimate a change in level and slope if its assumptions are credible.

Check that the figure, headline estimate and interval in your report answer the same question. For the Bayesian regression ITS and synthetic control models used here, `effect_summary()` reports the expected-baseline gap and has no predictive selector. If you draw a predictive interval separately, label it explicitly so readers know why it differs from the summary. The {ref}`fitted study <impact-uncertainty-fitted>` used separate observation draws for the predictive comparison.

On the Monday in this example, you can say with certainty that revenue was £10,000 above a known £100,000 baseline. It takes a credible comparison with an untreated Monday to judge how unusual that was. It takes a credible study design to say why it happened.

## References

:::{bibliography}
:filter: docname in docnames
:::
