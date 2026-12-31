---
myst:
  html_meta:
    description: "How to interpret causal effect estimates, posterior intervals and confidence intervals in CausalPy examples."
"og:description": "How to interpret causal effect estimates, posterior intervals and confidence intervals in CausalPy examples."
---

# Statistical Reporting in CausalPy

When reporting an effect, name the fitted model, the quantity you estimated and the kind of interval you used.

## Model Types and Statistical Approaches

A model fit alone does not tell you what an interval describes. The two regression discontinuity examples below both use scikit-learn, but only one reports an interval for the jump.

| Example | Fitted model | What the example reports |
| --- | --- | --- |
| {doc}`Bayesian difference in differences <../notebooks/difference-in-differences-pymc>` | PyMC linear regression | Posterior {term}`highest density interval` (HDI) for the treatment effect |
| {doc}`Two-group difference in differences <../notebooks/difference-in-differences-sklearn>` | scikit-learn linear regression | t-based {term}`confidence interval` (CI) for the group-by-period interaction |
| {doc}`Synthetic control <../notebooks/synthetic-control-sklearn>` | `WeightedProportion` with non-negative weights that sum to one | t-based CIs for the average and cumulative post-treatment gaps, conditional on the fitted {term}`counterfactual` |
| {doc}`Sharp regression discontinuity <../notebooks/regression-discontinuity-sklearn>` | Linear regression, Gaussian process and spline fits | t-based CI for the jump at the cutoff in the final spline model |
| {doc}`Drinking age <../notebooks/regression-discontinuity-drinking-sklearn>` | scikit-learn linear regression | Point estimate of the jump in mortality at age 21. The notebook calls `summary()` without requesting an effect interval. |

## Experiment Support

The `effect_summary()` method is available for the following experiment types:

| Experiment Type | PyMC Models | scikit-learn models |
| --- | --- | --- |
| Difference-in-Differences | ✅ Full support | ✅ Full support |
| Regression Discontinuity | ✅ Full support | ✅ Full support |
| Regression Kink | ✅ Full support | ❌ Not implemented |
| Interrupted Time Series | ✅ Full support | ✅ Full support |
| Synthetic Control | ✅ Full support | ✅ Full support |
| PrePostNEGD | ✅ Full support | ❌ Not implemented |
| Instrumental Variable | ❌ Not available | ❌ Not available |
| Inverse Propensity Weighting | ❌ Not available | ❌ Not available |

:::{note}
For experiments marked with ❌, use the experiment's `.summary()` method for results.
:::

---

## Bayesian Statistics (PyMC Models)

When you use PyMC models, CausalPy performs Bayesian inference, yielding posterior distributions for causal effects. The reported statistics summarize these posterior distributions.

### Point Estimates

**Mean**

- The average of the posterior distribution
- Represents the expected value of the causal effect
- **When to use:** Most commonly reported point estimate; balances all posterior information
- **Interpretation:** "The average estimated effect is X"

**Median**

- The middle value of the posterior distribution (50th percentile)
- Divides the posterior probability mass in half
- **When to use:** Preferred when the posterior is skewed; more robust to outliers
- **Interpretation:** "There's a 50% probability the effect is above/below X"

:::{important}
For symmetric posteriors, mean and median are nearly identical. For skewed posteriors, they may differ substantially. Report both to give readers a complete picture.
:::

### Uncertainty Quantification

**HDI (Highest Density Interval)**

- A {term}`credible interval` containing the specified percentage of posterior probability (default: 95%)
- Reported as `hdi_lower` and `hdi_upper` in summary tables
- The narrowest interval containing the specified probability mass
- **Interpretation:** "We can be 95% certain the true effect lies between X and Y"
- **Key difference from CI:** This is a probability statement about the parameter itself, not about the procedure

:::{note}
Public `effect_summary()` methods take `alpha`, not `hdi_prob`: their HDI coverage is `1 - alpha`. The default `alpha=0.05` therefore reports a 95% HDI, while `alpha=0.025` reports a 97.5% HDI. This is independent of the project-wide `HDI_PROB = 0.94` setting used by other reporting and plotting APIs, so one experiment can legitimately show a 95% summary HDI and 94% plot bands.
:::

**Example interpretation:**

```text
mean: 2.5, 95% HDI: [1.2, 3.8]
```

"The estimated effect is 2.5 on average, and we can be 95% certain the true effect lies between 1.2 and 3.8."

### Posterior Tail Summaries

`direction` selects the tail summary that `effect_summary()` reports; it does not infer a direction from the posterior mean and does not change the HDI+ROPE conclusion.

- `direction="increase"` reports `p_gt_0 = P(effect > 0)`.
- `direction="decrease"` reports `p_lt_0 = P(effect < 0)`.
- `direction="two-sided"` reports `p_two_sided = 2 × min(P(effect > 0), P(effect < 0))` as a two-sided tail probability.

The table also retains `prob_of_effect = 1 - p_two_sided` for compatibility. This is a tail-derived score, not a posterior probability that the effect is non-zero: with a continuous posterior, `P(effect != 0)` is generally one regardless of that score. Tail summaries are descriptive evidence, not a binary credible/not-credible verdict.

### ROPE and Practical Significance

`min_effect` is the smallest absolute effect that is practically meaningful. It must be finite and non-negative; `0` is valid and creates the point ROPE `[0, 0]`.

#### The `p_rope` table column

For compatibility, the optional `p_rope` column is a direction-sensitive strict exceedance probability:

1. `direction="increase"`: `P(effect > min_effect)`.
2. `direction="decrease"`: `P(effect < -min_effect)`.
3. `direction="two-sided"`: `P(|effect| > min_effect)`.

It is not the probability mass inside the ROPE and is not the input to CausalPy's prose conclusion.

#### The HDI+ROPE conclusion

When you supply `min_effect`, CausalPy instead uses the closed, symmetric ROPE `[-min_effect, min_effect]` and compares the reported HDI `[L, U]` with it.

- If `U < -min_effect` or `L > min_effect`, the HDI is entirely outside the ROPE: the effect is **practically significant**.
- If `-min_effect <= L` and `U <= min_effect`, the HDI is entirely inside the ROPE: the effect is **practically equivalent to zero**.
- Otherwise the HDI overlaps the ROPE: the result is **inconclusive**.

Because the ROPE is closed, an HDI that only touches `-min_effect` or `min_effect` is inconclusive unless it is wholly inside. The report gives the posterior mass below, inside, and above the ROPE; samples exactly on a boundary count as inside, so those three masses partition the finite posterior draws. For time-series summaries with `cumulative=True`, CausalPy reports the same decision and mass breakdown separately for the average and cumulative effects.
Non-finite posterior draws are excluded consistently from the reported mean, median, HDI, tail summary, ROPE masses, and conclusion; CausalPy raises `ValueError` if no finite posterior draws remain.

Without `min_effect`, `effect_summary()` remains strictly descriptive: it reports the interval, the requested tail summary, and any requested relative effect, but gives no binary or practical-significance verdict.

#### Scope of the HDI+ROPE verdict

The HDI+ROPE verdict accounts for only part of the relevant uncertainty. It is a within-model statement: it propagates posterior uncertainty about the effect parameter conditional on the model, its priors, and the observed data—and nothing else. Thus, a practically significant, practically equivalent, or inconclusive verdict describes practical significance only within those modelling assumptions.

It does not represent design or identification uncertainty: whether the counterfactual is credible, whether parallel trends hold, whether a synthetic-control donor reconstruction holds, or how much a comparable period or unit moves when no intervention happened at all.

`PlaceboInTime` can calibrate that missing uncertainty when it identifies a placebo null: it re-fits the analysis at pre-treatment placebo dates, where no intervention occurred, and learns how the design and estimator behave under that status quo. This calibration complements, rather than replaces, HDI+ROPE. Use HDI+ROPE for the within-model practical/sign statement and the identified placebo null to assess whether that conclusion remains distinctive after design and identification uncertainty are included. A valid placebo null is not always available: `PlaceboInTime` returns **INCONCLUSIVE** when it cannot identify one, for example because too few folds are usable or the usable folds do not identify a between-fold spread.

For a check with an identified null, `cp.checks.operating_characteristics()` gives the exact, deterministic operating curve of the calibrated design. Conditional on each true effect size, its curve separates correct detection, wrong-sign misclassification, and indeterminate outcomes under the same ROPE decision rule. This is different from assurance: assurance is that conditional detection curve integrated against an explicit expected-effect prior. See {doc}`sensitivity checks <../notebooks/sensitivity_checks>` for the placebo workflow and its availability conditions.

```python
summary = result.effect_summary(direction="increase", min_effect=1.0)
print(summary.table["p_rope"])  # P(effect > 1.0)
print(summary.text)  # HDI+ROPE conclusion and below/inside/above masses
```

:::{important}
Choose `min_effect` from domain knowledge: it should reflect the smallest effect that would justify the intervention cost or be scientifically meaningful.
:::

---

(frequentist-statistics-scikit-learn-ols-models)=

## Frequentist Statistics

In the scikit-learn examples above that call `effect_summary()`, the columns `ci_lower` and `ci_upper` give the limits of a two-sided t-based confidence interval. The default `alpha=0.05` gives a 95% interval.

### Point Estimates

For difference in differences, the interaction coefficient measures the change in the treated group minus the change in the control group. For regression discontinuity, the jump is the fitted value just above the cutoff minus the fitted value just below it. The two predictions can depend on several coefficients.

For synthetic control, each gap is the observed outcome minus the fitted synthetic control. The average and cumulative rows summarize the same gaps over the selected post-treatment window.

### Uncertainty Quantification

**Standard Errors**

- The ordinary least squares (OLS) fits use the residual variance and the design matrix to estimate the standard error of the interaction or the jump.
- The `WeightedProportion` example uses the sample standard deviation of the gaps. For `n` independent periods, the standard error of the average is that standard deviation divided by `sqrt(n)`. For the sum, multiply it by `sqrt(n)` instead. This calculation holds the fitted donor weights fixed and does not account for serial correlation.

**Example interpretation:**

```text
mean: 2.5, 95% CI: [1.1, 3.9]
```

"The estimated effect is 2.5. If we repeated this study many times, 95% of such confidence intervals would contain the true effect."

:::{important}
**Bayesian HDI vs Frequentist CI:** While numerically similar, they have fundamentally different interpretations. The HDI makes a direct probability statement about the parameter ("95% probability the effect is in this range"), while the CI makes a statement about the procedure ("95% of such intervals would contain the true parameter").
:::

### Hypothesis Testing

**p-values**

- The probability of observing data at least as extreme as what we observed, assuming the null hypothesis (no effect) is true
- Reported as `p_value` in summary tables
- **Common threshold:** p < 0.05 is often used as evidence against the null hypothesis
- **Interpretation:** Lower p-values indicate stronger evidence against no effect

**Correct interpretation:**

- p = 0.03: "If there were truly no effect, we'd observe data this extreme only 3% of the time"
- **NOT:** "There's a 97% probability of an effect" (this is a Bayesian interpretation)

**Common pitfalls to avoid:**

1. ❌ "p = 0.06 means no effect" → The p-value doesn't prove the null hypothesis
2. ❌ "p < 0.05 means the effect is important" → Statistical significance ≠ practical significance
3. ❌ "p = 0.01 is better than p = 0.04" → Both provide evidence against the null; the effect size matters more
4. ❌ "p > 0.05 proves no effect" → Absence of evidence is not evidence of absence

**Decision guidance:**

- p < 0.05: Conventional threshold for "statistical significance"
- p < 0.01: Stronger evidence against the null
- p > 0.05: Insufficient evidence to reject the null (but doesn't prove no effect)

:::{note}
Always report the actual p-value and effect size, not just whether p < 0.05. The magnitude and confidence interval of the effect are often more informative than the p-value alone.
:::

**t-statistics and degrees of freedom**

- For a null effect of zero, the t-statistic is the estimated effect divided by its standard error.
- The OLS examples use `n - p` degrees of freedom for `n` observations and `p` fitted coefficients. The synthetic control example uses `n - 1` for `n` post-treatment gaps.
- For the same degrees of freedom, a larger absolute t-statistic gives a smaller two-sided p-value.

---

## Choosing Between Approaches

### When to use Bayesian inference (PyMC models):

- ✅ You want direct probability statements about effects
- ✅ You have prior information to incorporate
- ✅ You need uncertainty quantification for complex hierarchical models
- ✅ You want to test against meaningful effect sizes (ROPE)
- ✅ Small to moderate sample sizes where uncertainty matters

(when-to-use-frequentist-inference-ols-models)=

### When to use frequentist inference

- ✅ You need computational speed (OLS is faster)
- ✅ Your audience expects classical statistical inference
- ✅ Large sample sizes where approaches converge
- ✅ Simple linear models without hierarchy
- ✅ You want to align with traditional econometric practice

:::{important}
Both approaches are valid and will often lead to similar conclusions, especially with larger sample sizes. The choice often depends on your field's conventions, computational constraints, and whether you value direct probabilistic interpretation (Bayesian) or long-run frequency guarantees (frequentist).
:::

---

## Summary Statistics by Effect Type

### Scalar Effects (DiD, RD, Regression Kink)

For experiments with a single causal effect parameter:

**Bayesian output:**

- One row with: mean, median, hdi_lower, hdi_upper
- Tail probabilities: p_gt_0 (or p_lt_0, or p_two_sided + prob_of_effect)
- Optional: p_rope (if min_effect specified)

**Frequentist output:**

- One row with: mean, ci_lower, ci_upper, p_value

### Time-Series Effects (ITS, Synthetic Control)

For experiments with multiple post-treatment time points:

**Two aggregation levels:**

1. **Average effect:** Mean effect across the post-treatment window
2. **Cumulative effect:** Sum of effects across the post-treatment window

**Additional statistics:**

- **Relative effects:** Percentage change relative to counterfactual
  - `relative_mean`: Effect size as percentage of counterfactual
  - `relative_hdi_lower` / `relative_hdi_upper` (Bayesian)
  - `relative_ci_lower` / `relative_ci_upper` (frequentist)

---

## Usage Examples

### Understanding the Output

The `effect_summary()` method returns an `EffectSummary` object with two attributes:

**Numerical Summary (.table):**

Returns a pandas DataFrame with all statistics:

```python
summary = result.effect_summary()
print(summary.table)
```

**Prose Summary (.text):**

Returns a human-readable interpretation ready for reports:

```python
print(summary.text)
# Output: "The average treatment effect was 2.50 (95% HDI [1.20, 3.80]). The posterior probability of an increase is 0.975."
```

### Basic usage (default Bayesian):

```python
import causalpy as cp

# Fit experiment with PyMC model
result = cp.DifferenceInDifferences(...)

# Get effect summary with default settings
summary = result.effect_summary()
print(summary.text)  # Prose interpretation
print(summary.table)  # Numerical summary
```

### With directional hypothesis:

```python
# Test for an increase
summary = result.effect_summary(direction="increase")  # Reports p_gt_0

# Test for a decrease
summary = result.effect_summary(direction="decrease")  # Reports p_lt_0

# Two-sided tail summary
summary = result.effect_summary(direction="two-sided")  # Reports p_two_sided
```

### With a practical significance threshold:

```python
# Define effects smaller than 2.0 in magnitude as practically equivalent.
summary = result.effect_summary(
    direction="increase",
    min_effect=2.0,
)
print(summary.table)  # Includes the legacy direction-sensitive p_rope column.
print(summary.text)  # Reports an HDI+ROPE verdict and posterior ROPE masses.
```

### For time-series experiments with custom window:

```python
# ITS or Synthetic Control result
summary = result.effect_summary(
    window=(10, 20),  # Only analyze time points 10-20
    cumulative=True,   # Include cumulative effects
    relative=True      # Include percentage changes
)
```

---

## Further Reading

For deeper understanding of these statistical concepts:

- **Bayesian inference:** The [PyMC documentation](https://www.pymc.io/) provides excellent tutorials on Bayesian statistics
- **Causal inference:** See our :doc:`causal_written_resources` for recommended books
- **Statistical terms:** Refer to the :doc:`glossary` for concise definitions
- **Practical application:** Explore the example notebooks in our documentation showing these concepts in action

:::{seealso}

- :doc:`glossary` - Quick reference for statistical terms
- :doc:`causal_written_resources` - Books and articles on causal inference
- API documentation for the `effect_summary()` method

:::
