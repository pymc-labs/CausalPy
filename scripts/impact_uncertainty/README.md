# What should an impact interval cover?

**Decision proposal for [#1555](https://github.com/pymc-labs/CausalPy/issues/1555) · no change to library behaviour.** The same estimated £10k gap can have an interval above zero when compared with the expected baseline and an interval spanning zero when compared with a possible untreated outcome. A user should be able to tell which comparison they are looking at from the figure alone.

[Read the evidence](evidence.md) · [Inspect the decision matrix](decisions.md) · [Compare the mean](illustrative-conditional-mean.png) and [predictive](illustrative-predictive-outcome.png) designs

## Decisions for maintainers

1. **Select the default by question.** For a historical gap from what might have happened, favour a coherent predictive untreated path in supported Bayesian interrupted time series (ITS) and synthetic control (SC). For a fitted trend, favour its expected response. Keep paired structural effects, threshold contrasts, coefficients and weighted estimators on their own scales. Preserve the existing default while fitted validation and migration are outstanding.
2. **Separate the distribution from the claim.** Let a user inspect either gap. Name them “gap from the expected baseline” and “gap from a possible untreated outcome”. Describe a predictive tail as how often the untreated forecast falls below the observation. A claim about the probability treatment helped requires additional assumptions. Do not promote either gap to that claim automatically.
3. **Use one choice for a complete view.** Select the same target in plots, exports and applicable numerical summaries. Require honest capability declarations and explicit errors. Preserve underlying draws and the existing inputs to sensitivity checks and planning until separately validated. Keep an API path to the previous result.

**The case for staying with the mean.** Users may want a stable comparison to a trend, residual models can be wrong, and existing calibration and reports depend on that comparison. The [long-history benchmark](evidence.md#repeated-histories-and-futures) shows that this interval can be excellent for a gap from a mean while missing nearly all realised effects. The predictive alternative addresses the latter question but can also under-cover badly under serial dependence or drift. This is why changing a global default or silently switching based on backend availability would be unsafe.

## Figure decision

Both prototypes use the same synthetic observations, donor paths, point estimates and axis limits. Read the intervention week against zero in the middle panel, then compare the interval for the total at the last week. The changes come from the untreated distribution alone. Colours supplement the labels. The figure note specifies what varies, which uncertainties are shared and how the bounds were calculated.

| Gap from an expected baseline | Gap from a possible untreated outcome |
| --- | --- |
| [![Expected baseline interval in teal](illustrative-conditional-mean.png)](illustrative-conditional-mean.png) | [![Predictive outcome interval in purple](illustrative-predictive-outcome.png)](illustrative-predictive-outcome.png) |

These are synthetic design mockups with an illustrative Gaussian level and weight distribution. The baseline is a fixed weighted donor combination plus uncertain level. Each trajectory shares a single level and weight deviation across weeks. Weekly residuals are independent. The mockups use 94% equal-tailed intervals to illustrate panel labelling. The study separately tests 95% coverage. Neither mass is a proposed change to package defaults.

[PR #643](https://github.com/pymc-labs/CausalPy/pull/643) addresses [#295](https://github.com/pymc-labs/CausalPy/issues/295) by exposing the choice for plots and plot-data exports. It retains the existing stored draws for summaries. Keep the selector and the protection against plot calls changing a fit. Resolve the [labelling and backend gaps](decisions.md#plot-and-export-contract) before treating its figures as definitive. The simulation does not justify a global switch in that PR.

## Reproduce the decision inputs

From a synced checkout run the following commands. There are no network or external data requirements after dependency installation.

```sh
uv run python scripts/impact_uncertainty/study.py
uv run python scripts/impact_uncertainty/check_fits.py
MPLBACKEND=Agg uv run python scripts/impact_uncertainty/figures.py
```

The first command prints all scenarios and checks numerical controls. The second runs two small PyMC fits. The third regenerates the two illustrative PNGs in this directory. Outputs of the first two commands are interpreted in [the evidence note](evidence.md).

## Delivery sequence

- **Decision gate.** Agree on the questions, names, statistical scope, migration policy and proposed figure treatment. No production API, shipped default, notebook or backend changes are part of this study.
- **Capabilities and validation.** Reconcile [#1502](https://github.com/pymc-labs/CausalPy/issues/1502), [#1515](https://github.com/pymc-labs/CausalPy/pull/1515) and [#1459](https://github.com/pymc-labs/CausalPy/issues/1459) with upstream. Exercise actual fitted backends against the accepted targets under [#1556](https://github.com/pymc-labs/CausalPy/issues/1556). Record empirical error and uncertainty before changing defaults.
- **Implementation and migration.** Coordinate [#1557](https://github.com/pymc-labs/CausalPy/issues/1557) with #643. Verify the end-to-end path including downstream checks. Document how to reproduce earlier runs and where a historical alias requires special handling.
- **Definitive explanation.** [#1558](https://github.com/pymc-labs/CausalPy/issues/1558) owns the [teaching outline and notebook plan](decisions.md#definitive-knowledgebase-page). Once decisions ship, the knowledgebase owns user guidance. Retain this study as a dated decision record.
