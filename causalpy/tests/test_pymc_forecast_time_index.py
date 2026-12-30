#   Copyright 2022 - 2026 The PyMC Labs Developers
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
"""Timezone-aware design indexes must survive ``PyMCForecastModel.predict``."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from causalpy.pymc_forecast_models import PyMCForecastModel

pymc_forecast = pytest.importorskip("pymc_forecast", minversion="0.4")


class _RecordingForecaster:
    def __init__(self, model_fn, random_seed=None, **kwargs):
        self.forecast_kwargs = None

    def forecast(self, **kwargs):
        self.forecast_kwargs = kwargs
        return "forecast"

    def predict_in_sample(self, **kwargs):
        return "in-sample"


def _samples(result):
    dim = "time_future" if result == "forecast" else "time"
    draw = xr.DataArray(np.ones((1, 1, 4)), dims=("chain", "draw", dim))
    return {
        "forecast": draw,
        "mu_future": draw,
        "obs": draw,
        "mu": draw,
    }


def _design(index, n_coeffs: int) -> xr.DataArray:
    coeffs = [f"c{i}" for i in range(n_coeffs)]
    return xr.DataArray(
        np.zeros((len(index), n_coeffs)),
        dims=("obs_ind", "coeffs"),
        coords={"obs_ind": index, "coeffs": coeffs},
    )


def _fitted(has_covariates: bool) -> PyMCForecastModel:
    model = PyMCForecastModel(
        lambda covariates, data=None: None, forecaster=_RecordingForecaster
    )
    model._posterior = object()
    model._has_covariates = has_covariates
    model._treated_units = ["unit_0"]
    model._pf.prediction_samples = _samples
    return model


@pytest.mark.parametrize(
    "index",
    [
        pd.date_range(
            "2020-01-01", periods=4, freq="D", tz="America/New_York", name="obs_ind"
        ),
        pd.date_range("2020-01-01", periods=4, freq="D", name="obs_ind"),
        pd.RangeIndex(4, name="obs_ind"),
    ],
)
@pytest.mark.parametrize("out_of_sample", [False, True])
@pytest.mark.parametrize("n_coeffs", [0, 1])
def test_predict_keeps_the_design_index(index, out_of_sample, n_coeffs):
    """Returned ``obs_ind`` equals the design index, timezone included.

    ``DataArray.values`` on a timezone-aware coordinate is naive UTC, five
    hours later for midnight ``America/New_York``. That label must not be
    written back onto the draws or passed as ``future_index``.
    """
    model = _fitted(has_covariates=n_coeffs > 0)
    X = _design(index, n_coeffs)

    out = model.predict(X, out_of_sample=out_of_sample)

    pd.testing.assert_index_equal(
        out["posterior_predictive"].indexes["obs_ind"], index, exact=True
    )
    if out_of_sample and n_coeffs == 0:
        future_index = model.forecaster.forecast_kwargs["future_index"]
        pd.testing.assert_index_equal(future_index, index, exact=True)
