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
"""StateSpaceTimeSeries stores the conditional expectation in ``mu``."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import causalpy as cp

try:
    import pymc as pm
    from pymc_extras.prior import Prior
    from pymc_extras.statespace import structural as st
except ImportError:  # pragma: no cover
    pm = None
    Prior = None
    st = None

pytestmark = pytest.mark.skipif(
    pm is None or st is None,
    reason="pymc-extras is required for StateSpaceTimeSeries tests",
)


def _tile_one_draw(prior, n_draws: int) -> xr.DataTree:
    """Repeat one prior parameter vector so draws differ only by noise."""
    point = prior["prior"].dataset.isel(draw=0).drop_vars("draw")
    idata = xr.DataTree()
    idata["posterior"] = point.expand_dims(draw=np.arange(n_draws))
    idata["constant_data"] = prior["constant_data"]
    idata["observed_data"] = prior["observed_data"]
    return idata


def _kalman_mean(
    design: np.ndarray, state: np.ndarray, intercept: np.ndarray
) -> np.ndarray:
    """``d + Z @ x``, static or time-varying design."""
    if design.ndim == state.ndim + 1:
        projected = np.einsum("...tos,...ts->...to", design, state)
    else:
        projected = np.einsum("...os,...ts->...to", design, state)
    while intercept.ndim < projected.ndim:
        intercept = np.expand_dims(intercept, axis=-2)
    return projected + intercept


def test_mu_is_conditional_expectation_not_observation_noise():
    """Fixed parameters: ``mu`` ignores observation noise; ``y_hat`` does not."""
    rng = np.random.default_rng(0)
    n_obs = 16
    dates = pd.date_range("2020-01-01", periods=n_obs, freq="D")
    covariate = rng.normal(size=n_obs)
    y = 8 + 1.5 * covariate + rng.normal(0, 0.4, size=n_obs)
    y_da = xr.DataArray(
        y.reshape(-1, 1),
        dims=["obs_ind", "treated_units"],
        coords={"obs_ind": dates, "treated_units": ["unit_0"]},
    )
    x_da = xr.DataArray(
        covariate.reshape(-1, 1),
        dims=["obs_ind", "coeffs"],
        coords={"obs_ind": dates, "coeffs": ["x1"]},
    )
    model = cp.pymc_models.StateSpaceTimeSeries(
        level_order=1,
        seasonal_length=7,
        mode="FAST_COMPILE",
        trend_component=st.LevelTrend(order=1) + st.MeasurementError(),
        seasonality_component=st.FrequencySeasonality(season_length=7, name="freq"),
        priors={"sigma_MeasurementError": Prior("Gamma", alpha=2, beta=1)},
    )
    model.build(X=x_da, y=y_da)
    with model:
        prior = pm.sample_prior_predictive(draws=1, random_seed=3)

    n_draws = 6
    model.idata = _tile_one_draw(prior, n_draws)
    model.conditional_idata = model._smooth()
    prepared = model.predict(out_of_sample=False)
    mu = prepared["posterior_predictive"]["mu"]
    y_hat = prepared["posterior_predictive"]["y_hat"]

    matrices = model.ss_mod.sample_statespace_matrices(
        model.idata, matrix_names=["Z", "d"], progressbar=False
    )
    states = model.ss_mod.sample_filter_outputs(
        model.idata, filter_output_names="smoothed_states", progressbar=False
    )
    expected = _kalman_mean(
        matrices["posterior_predictive"]["Z"].values,
        states["posterior_predictive"]["smoothed_states"].values,
        matrices["posterior_predictive"]["d"].values,
    )[..., 0]
    np.testing.assert_allclose(
        mu.isel(treated_units=0).values, expected, rtol=1e-6, atol=1e-6
    )
    noisy = model.conditional_idata["smoothed_posterior_observed"].isel(
        observed_state=0
    )
    assert noisy.std("draw").max() > 1e-3
    assert not np.allclose(mu.isel(treated_units=0).values, noisy.values)
    assert y_hat.std("draw").max() > 1e-3

    future = pd.date_range(dates[-1] + pd.Timedelta(days=1), periods=3, freq="D")
    future_x = xr.DataArray(
        rng.normal(size=(3, 1)),
        dims=["obs_ind", "coeffs"],
        coords={"obs_ind": future, "coeffs": ["x1"]},
    )
    forecast = model.predict(future_x, out_of_sample=True)
    forecast_mu = forecast["posterior_predictive"]["mu"]
    forecast_y = forecast["posterior_predictive"]["y_hat"]
    assert forecast_mu.std("draw").max() < 1e-8
    assert forecast_y.std("draw").max() > 1e-2
    assert not np.allclose(forecast_mu.values, forecast_y.values)


def test_kalman_mean_accepts_a_static_design():
    """A design without a time axis still projects onto each smoothed state."""
    design = np.array([[[[1.0, 0.0]]]])
    state = np.array([[[[2.0, 3.0], [4.0, 5.0]]]])
    intercept = np.array([[[[0.5]]]])
    result = _kalman_mean(design, state, intercept)
    np.testing.assert_allclose(result, np.array([[[[2.5], [4.5]]]]))


def test_insample_mean_requires_an_initialized_state_space_model():
    """The Kalman mean is unavailable until the structural model exists."""
    model = cp.pymc_models.StateSpaceTimeSeries(
        level_order=1, seasonal_length=7, mode="FAST_COMPILE"
    )
    with pytest.raises(RuntimeError, match="State space model not initialized"):
        model._insample_observation_mean()


def test_insample_mean_keeps_a_time_indexed_intercept():
    """Do not re-expand an observation intercept that already has a time axis."""
    time = pd.date_range("2020-01-01", periods=3, freq="D")
    design = xr.DataArray(
        np.array([[[[[1.0, 0.0]], [[0.0, 1.0]], [[1.0, 1.0]]]]]),
        dims=("chain", "draw", "time", "observed_state", "state"),
        coords={"time": time},
    )
    intercept = xr.DataArray(
        np.array([[[[0.5], [1.5], [2.5]]]]),
        dims=("chain", "draw", "time", "observed_state"),
        coords={"time": time},
    )
    state = xr.DataArray(
        np.array([[[[2.0, 3.0], [4.0, 5.0], [6.0, 7.0]]]]),
        dims=("chain", "draw", "time", "state"),
        coords={"time": time},
    )

    class _Matrices:
        def sample_statespace_matrices(
            self, idata, matrix_names=None, progressbar=False
        ):
            return xr.DataTree.from_dict(
                {"posterior_predictive": xr.Dataset({"Z": design, "d": intercept})}
            )

        def sample_filter_outputs(
            self, idata, filter_output_names=None, progressbar=False
        ):
            return xr.DataTree.from_dict(
                {"posterior_predictive": xr.Dataset({"smoothed_states": state})}
            )

    model = cp.pymc_models.StateSpaceTimeSeries(
        level_order=1, seasonal_length=7, mode="FAST_COMPILE"
    )
    model.ss_mod = _Matrices()
    mu = model._insample_observation_mean()
    np.testing.assert_allclose(
        mu.isel(treated_units=0).values, np.array([[[2.5, 6.5, 15.5]]])
    )


def test_forecast_rejects_an_array_scenario_for_several_exogenous_series():
    """An array scenario is unambiguous only when one exogenous series was fit."""
    combined = (
        st.LevelTrend(order=1)
        + st.FrequencySeasonality(season_length=7, name="freq")
        + st.Regression(name="other", state_names=["z"], innovations=False)
        + st.Regression(name="exog", state_names=["x1"], innovations=False)
    )
    model = cp.pymc_models.StateSpaceTimeSeries(
        level_order=1, seasonal_length=7, mode="FAST_COMPILE"
    )
    model.ss_mod = combined.build(mode="FAST_COMPILE")
    dates = pd.date_range("2020-01-01", periods=4, freq="D")
    idata = xr.DataTree()
    idata["observed_data"] = xr.Dataset(coords={"time": dates})
    model.idata = idata
    with pytest.raises(ValueError, match="more than one exogenous"):
        model._forecast(start=dates[-1], periods=2, scenario=np.ones((2, 1)))
