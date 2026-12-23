#   Copyright 2026 - 2026 The PyMC Labs Developers
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.
"""Check the current Bayesian ITS and synthetic-control summaries on two fixed datasets.

Run with `uv run python scripts/impact_uncertainty/check_fits.py`.
The public effect summaries for these two models use the expected counterfactual response (`mu`).
They offer no option to select predictive outcome draws as the counterfactual.
This smoke check verifies the reported target on two fits and does not estimate coverage.
"""

import arviz as az
import numpy as np
import pandas as pd
import xarray as xr
from pymc_extras.prior import Prior

import causalpy as cp

N_PRE = 80
N_POST = 8
ALPHA = 0.05
SAMPLE_KWARGS = {
    "chains": 4,
    "cores": 1,
    "draws": 600,
    "tune": 600,
    "target_accept": 0.9,
    "progressbar": False,
}
PRIOR_SAMPLE_KWARGS = {"draws": 200, "random_seed": 103}


def _check(
    label: str,
    experiment: cp.InterruptedTimeSeries | cp.SyntheticControl,
    post_design: xr.DataArray,
    post_outcomes: xr.DataArray,
    expected_untreated: np.ndarray,
    effect: float,
) -> None:
    """Compare the public report with observed-minus-mu for the same draws."""
    idata = experiment.idata
    assert idata is not None
    params = idata.posterior.to_dataset()[["beta", "y_hat_sigma"]]
    rhat = np.asarray(az.rhat(params, method="rank").to_dataarray())
    ess = np.asarray(az.ess(params, method="bulk").to_dataarray())
    divergences = int(idata.sample_stats["diverging"].sum())
    assert divergences == 0, f"{label}: {divergences} divergences"
    assert np.isfinite(rhat).all() and rhat.max() < 1.01, f"{label}: R-hat {rhat}"
    assert np.isfinite(ess).all() and ess.min() >= 400, f"{label}: bulk ESS {ess}"

    fitted = experiment.result
    draws = experiment.model.predict(post_design, out_of_sample=True)
    mu = draws.posterior_predictive["mu"]
    xr.testing.assert_allclose(mu, fitted.predictions_post)
    observed, mu = xr.align(post_outcomes, mu, join="exact")
    gaps = (observed - mu).transpose("chain", "draw", "obs_ind", "treated_units")
    xr.testing.assert_allclose(
        gaps
        if "treated_units" in fitted.impact_post.dims
        else gaps.isel(treated_units=0),
        fitted.impact_post,
    )
    gap = gaps.isel(treated_units=0, drop=True)

    score = fitted.score
    assert score is not None
    average_truth = float(np.mean(observed.values.ravel() - expected_untreated))
    print(f"\n{label}")
    print(f"  Planted effect per period  {effect:+.3f}")
    print(f"  Known average gap from the true untreated mean  {average_truth:+.3f}")
    print(
        f"  Pre-period R² {score['unit_0_r2']:.3f}, divergences {divergences}, "
        f"max R-hat {rhat.max():.3f}, min bulk ESS {ess.min():.0f}"
    )
    table = experiment.effect_summary(alpha=ALPHA, relative=False).table
    for row, values in (
        ("average", gap.mean("obs_ind")),
        ("cumulative", gap.sum("obs_ind")),
    ):
        summary = table.loc[row]
        lower, upper = np.asarray(az.hdi(values, prob=1 - ALPHA, skipna=True)).ravel()
        np.testing.assert_allclose(
            summary[["mean", "hdi_lower", "hdi_upper", "p_gt_0"]].to_numpy(dtype=float),
            [float(values.mean()), lower, upper, float((values > 0).mean())],
        )
        print(
            f"  {row.capitalize()} gap {summary['mean']:+.3f}, "
            f"95% HDI [{lower:+.3f}, {upper:+.3f}], "
            f"P(gap > 0) {summary['p_gt_0']:.3f}"
        )


def _its() -> None:
    """A zero-effect interruption with Gaussian outcomes and a known linear trend."""
    rng = np.random.default_rng(71)
    time = np.arange(N_PRE + N_POST)
    trend = (time - (N_PRE - 1) / 2) / (N_PRE / 2)
    expected_untreated = 10 + 1.5 * trend
    outcome = expected_untreated + rng.normal(scale=0.8, size=time.size)
    data = pd.DataFrame({"y": outcome, "trend": trend}, index=time)
    model = cp.pymc_models.LinearRegression(
        priors={
            "beta": Prior(
                "Normal",
                mu=[10.0, 0.0],
                sigma=[2.0, 2.0],
                dims=["treated_units", "coeffs"],
            )
        },
        sample_kwargs={**SAMPLE_KWARGS, "random_seed": 101},
        prior_sample_kwargs=PRIOR_SAMPLE_KWARGS,
    )
    experiment = cp.InterruptedTimeSeries(
        data, N_PRE, formula="y ~ 1 + trend", model=model
    ).fit()
    _check(
        "Bayesian interrupted time series",
        experiment,
        experiment.post_design["X"],
        experiment.post_design["y"],
        expected_untreated[N_PRE:],
        0.0,
    )


def _synthetic_control() -> None:
    """An additive treatment effect with known, stable donor weights."""
    rng = np.random.default_rng(9)
    size = N_PRE + N_POST
    donors = (
        10
        + np.array([-6.0, 0.0, 6.0])
        + rng.normal(scale=1.2, size=(size, 1))
        + rng.normal(scale=1.4, size=(size, 3))
    )
    expected_untreated = donors @ [0.2, 0.3, 0.5]
    effect = 1.0
    outcome = expected_untreated + rng.normal(scale=0.8, size=size)
    outcome[N_PRE:] += effect
    donor_names = ["a", "b", "c"]
    data = pd.DataFrame(donors, columns=donor_names).assign(treated=outcome)
    model = cp.pymc_models.WeightedSumFitter(
        priors={
            "y_hat": Prior(
                "Normal",
                sigma=Prior("HalfNormal", sigma=1.0, dims=["treated_units"]),
                dims=["obs_ind", "treated_units"],
            )
        },
        sample_kwargs={**SAMPLE_KWARGS, "random_seed": 102},
        prior_sample_kwargs=PRIOR_SAMPLE_KWARGS,
    )
    experiment = cp.SyntheticControl(
        data,
        N_PRE,
        control_units=donor_names,
        treated_units=["treated"],
        model=model,
    ).fit()
    _check(
        "Bayesian synthetic control",
        experiment,
        experiment.post_design["control"],
        experiment.post_design["treated"],
        expected_untreated[N_PRE:],
        effect,
    )


if __name__ == "__main__":
    print("Two fixed synthetic fits. These checks do not estimate coverage.")
    _its()
    _synthetic_control()
