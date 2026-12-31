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
"""Tests for the pymc-forecast model-provider adapter behind
InterruptedTimeSeries (issue #1013)."""

from importlib.metadata import version

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
import pytest
import xarray as xr
from matplotlib import pyplot as plt
from packaging.specifiers import SpecifierSet

import causalpy as cp
from causalpy._arviz_compat import hdi_bounds
from causalpy.constants import HDI_PROB
from causalpy.experiments.model_adapter import (
    PyMCForecastAdapter,
    make_model_adapter,
)
from causalpy.pymc_forecast_models import PyMCForecastModel
from causalpy.utils import round_num

pymc_forecast = pytest.importorskip("pymc_forecast", minversion="0.4")
if not SpecifierSet(">=0.4,<0.5").contains(
    pymc_forecast.__version__, prereleases=False
):
    pytest.skip("requires pymc-forecast>=0.4,<0.5", allow_module_level=True)

# Genuine pm.sample is autouse for this module, including the fast path.
# Marking one recovery would leave the other fits on the PR job.
pytestmark = pytest.mark.correctness


@pytest.fixture(scope="module", autouse=True)
def real_pymc_sampling():
    """Use genuine posterior draws for this forecast-adapter module."""
    import pymc as pm
    import pymc.sampling.mcmc

    patched = pm.sample
    pm.sample = pymc.sampling.mcmc.sample
    yield
    pm.sample = patched


# The y ~ 1 + t design leaves intercept and slope strongly correlated
# (unscaled t), so give NUTS a real warmup budget: tune=200 produced a
# badly adapted mass matrix and a biased posterior on CI's platform.
sample_kwargs = {
    "draws": 500,
    "tune": 1000,
    "chains": 2,
}

fast_sample_kwargs = {
    "draws": 100,
    "tune": 100,
    "chains": 2,
    "progressbar": False,
}

TRUE_EFFECT = 2.0


def linear_model(covariates, data=None):
    """Static regression on the patsy design matrix (intercept + trend)."""
    h = pymc_forecast.Horizon.from_data(covariates, data)
    beta = pm.Normal("beta", 0.0, 2.0, dims="covariate")
    sigma = pm.HalfNormal("sigma", 1.0)
    mu = pt.dot(covariates.values, beta)
    pymc_forecast.predict(
        h,
        lambda name, m, dims, observed: pm.Normal(
            name, m, sigma, dims=dims, observed=observed
        ),
        mu,
    )


class LocalLevel(pymc_forecast.ForecastingModel):  # type: ignore[name-defined]
    """Covariate-free local-level (random-walk drift) model."""

    def model(self, covariates, data=None):
        drift = self.innovations("drift", pm.Normal.dist(0.0, 0.1))
        sigma = pm.HalfNormal("sigma", 1.0)
        self.predict(
            lambda name, m, dims, observed: pm.Normal(
                name, m, sigma, dims=dims, observed=observed
            ),
            pt.cumsum(drift),
        )


@pytest.fixture(scope="module")
def its_data():
    """Linear trend with a known level shift after treatment."""
    rng = np.random.default_rng(42)
    dates = pd.date_range("2020-01-01", periods=100, freq="D")
    t = np.arange(100)
    y = 2.0 + 0.05 * t + rng.normal(0, 0.3, 100)
    y[70:] += TRUE_EFFECT
    df = pd.DataFrame({"y": y, "t": t.astype(float)}, index=dates)
    return df, dates[70]


def make_forecast_model():
    return PyMCForecastModel(
        linear_model,
        forecaster_kwargs=dict(sample_kwargs),
        num_samples=200,
        random_seed=42,
    )


def make_fast_forecast_model():
    """Small HMC schedule for forecast-placebo control-flow tests."""
    return PyMCForecastModel(
        linear_model,
        forecaster_kwargs=dict(fast_sample_kwargs),
        num_samples=50,
        random_seed=42,
    )


@pytest.fixture(scope="module")
def forecast_result(its_data):
    df, treatment_time = its_data
    return cp.InterruptedTimeSeries(
        df,
        treatment_time,
        formula="y ~ 1 + t",
        model=make_forecast_model(),
    ).fit()


@pytest.fixture(scope="module")
def pymc_result(its_data):
    df, treatment_time = its_data
    return cp.InterruptedTimeSeries(
        df,
        treatment_time,
        formula="y ~ 1 + t",
        model=cp.pymc_models.LinearRegression(
            sample_kwargs={**sample_kwargs, "progressbar": False, "random_seed": 42}
        ),
    ).fit()


@pytest.mark.integration
class TestRoundTripAgainstPyMCBackend:
    """Fit pre / forecast post-as-untreated / compare canonical draw-level impacts by subtracting posterior ``mu`` from observed outcomes."""

    def test_output_contract_matches_pymc_backend(self, forecast_result, pymc_result):
        """Draw-level posterior-predictive output mirrors the native backend."""
        for result in (forecast_result, pymc_result):
            mu = result.result.predictions_post
            assert mu.dims == ("chain", "draw", "obs_ind", "treated_units")
            assert list(mu.coords["treated_units"].values) == ["unit_0"]
            pd.testing.assert_index_equal(
                pd.Index(mu.coords["obs_ind"].values),
                result.datapost.index,
                check_names=False,
            )

    def test_impact_recovers_true_effect(self, forecast_result, pymc_result):
        """Both backends recover the simulated level shift at the draw level."""
        for result in (forecast_result, pymc_result):
            impact = result.result.impact_post
            assert set(impact.dims) == {"chain", "draw", "obs_ind"}
            assert impact.dims[-1] == "obs_ind"
            mean_impact = float(impact.mean(("chain", "draw")).mean())
            assert mean_impact == pytest.approx(TRUE_EFFECT, abs=0.5)
        forecast_mean = float(
            forecast_result.result.impact_post.mean(("chain", "draw")).mean()
        )
        pymc_mean = float(pymc_result.result.impact_post.mean(("chain", "draw")).mean())
        assert forecast_mean == pytest.approx(pymc_mean, abs=0.5)

    def test_cumulative_impact(self, forecast_result):
        cum = forecast_result.result.impact_post_cumulative
        assert "obs_ind" in cum.dims
        last = float(cum.isel(obs_ind=-1).mean(("chain", "draw")).squeeze())
        n_post = len(forecast_result.datapost)
        assert last == pytest.approx(TRUE_EFFECT * n_post, rel=0.4)

    def test_score_matches_pymc_shape(self, forecast_result, pymc_result):
        assert list(forecast_result.result.score.index) == list(
            pymc_result.result.score.index
        )
        assert forecast_result.result.score["unit_0_r2"] > 0.7

    def test_plot_and_summaries_smoke(self, forecast_result, capsys):
        fig, ax = forecast_result.plot(show=False)
        assert len(ax) == 3
        forecast_result.summary()
        assert "Model parameters:" in capsys.readouterr().out
        summary = forecast_result.effect_summary()
        assert len(summary.text) > 0
        plot_df = forecast_result.get_plot_data()
        assert {"prediction", "impact"}.issubset(plot_df.columns)

    def test_summaries_and_plot_data_without_plotting(
        self, forecast_result, capsys, monkeypatch
    ):
        """Forecast summary and plot-data contracts remain observable when
        generic plotting is unavailable."""

        def fail_if_plot_called(*args, **kwargs):
            raise AssertionError("summary helpers must not call plot()")

        monkeypatch.setattr(forecast_result, "plot", fail_if_plot_called)
        forecast_result.summary()
        assert "Model parameters:" in capsys.readouterr().out
        summary = forecast_result.effect_summary()
        assert len(summary.text) > 0
        plot_df = forecast_result.get_plot_data()
        assert {"prediction", "impact"}.issubset(plot_df.columns)

    def test_experiment_reports_bayesian_backend(self, forecast_result):
        assert forecast_result._model_backend.is_bayesian
        assert forecast_result._model_backend.kind == "pymc-forecast"
        assert forecast_result.idata.posterior is not None

    def test_mu_is_noise_free(self, forecast_result):
        """mu carries the upstream noise-free latent (mu/mu_future), so it is
        strictly narrower than the posterior predictive y_hat."""
        for X, mu, out_of_sample in (
            (
                forecast_result.pre_design["X"],
                forecast_result.result.predictions_pre,
                False,
            ),
            (
                forecast_result.post_design["X"],
                forecast_result.result.predictions_post,
                True,
            ),
        ):
            full_prediction = forecast_result.model.predict(
                X, out_of_sample=out_of_sample
            )
            y_hat = full_prediction["posterior_predictive"]["y_hat"]
            mu_spread = float(mu.std(("chain", "draw")).mean())
            y_hat_spread = float(y_hat.std(("chain", "draw")).mean())
            assert mu_spread < y_hat_spread
        # impact is computed from mu, i.e. excludes observation noise
        impact_spread = float(
            forecast_result.result.impact_post.std(("chain", "draw")).mean()
        )
        assert impact_spread == pytest.approx(
            float(
                forecast_result.result.predictions_post.std(("chain", "draw")).mean()
            ),
            rel=1e-6,
        )

    def test_predictions_are_draw_coherent(self, forecast_result):
        """One posterior is drawn at fit time and shared by every predictive
        call: mu is a deterministic function of the shared draws, so repeated
        calls reproduce it exactly, and pre/post mu come from the same draws
        (checked through the linear model: mu = X @ beta draw-for-draw)."""
        model = forecast_result.model
        posterior = forecast_result.idata.posterior
        for X, pred, out_of_sample in (
            (
                forecast_result.pre_design["X"],
                forecast_result.result.predictions_pre,
                False,
            ),
            (
                forecast_result.post_design["X"],
                forecast_result.result.predictions_post,
                True,
            ),
        ):
            mu = pred
            expected = xr.dot(
                posterior["beta"],
                X.rename({"coeffs": "covariate"}),
                dim="covariate",
            )
            np.testing.assert_allclose(
                mu.isel(treated_units=0).transpose("chain", "draw", "obs_ind").values,
                expected.transpose("chain", "draw", "obs_ind").values,
                rtol=1e-5,
            )
            again = model.predict(X, out_of_sample=out_of_sample)
            np.testing.assert_allclose(
                mu.values, again["posterior_predictive"]["mu"].values, rtol=1e-6
            )


@pytest.mark.integration
def test_covariate_free_future_index_path(its_data):
    """A covariate-free model forecasts over the post-period index via
    ``forecast(future_index=...)``."""
    df, treatment_time = its_data
    result = cp.InterruptedTimeSeries(
        df,
        treatment_time,
        formula="y ~ 0",
        model=PyMCForecastModel(
            LocalLevel(),
            forecaster_kwargs=dict(fast_sample_kwargs),
            num_samples=50,
            random_seed=42,
        ),
    ).fit()
    mu = result.result.predictions_post
    assert mu.dims == ("chain", "draw", "obs_ind", "treated_units")
    pd.testing.assert_index_equal(
        pd.Index(mu.coords["obs_ind"].values),
        result.datapost.index,
        check_names=False,
    )
    # A local level frozen at treatment time underestimates the trend, but the
    # level shift must dominate the impact estimate.
    mean_impact = float(result.result.impact_post.mean(("chain", "draw")).mean())
    assert mean_impact > TRUE_EFFECT / 2


@pytest.mark.integration
@pytest.mark.parametrize("explicit_expectation", [True, False])
def test_linked_predictions_use_outcome_scale_expectations(explicit_expectation):
    """An explicit count expectation wins over log mu; inverse-linked mu remains a supported fallback."""

    def count_model(covariates, data=None):
        h = pymc_forecast.Horizon.from_data(covariates, data)
        beta = pm.Normal("beta", 0, 2, dims="covariate")
        eta = pt.dot(covariates.values, beta)
        expected = pt.exp(eta)
        if explicit_expectation:
            pymc_forecast.predict(
                h,
                lambda latent: pm.Poisson.dist(mu=pt.exp(latent)),
                eta,
                expected_observation=expected,
            )
        else:
            pymc_forecast.predict(h, lambda mu: pm.Poisson.dist(mu=mu), expected)

    dates = pd.date_range("2020-01-01", periods=40, freq="D")
    x = np.linspace(-1, 1, len(dates))
    frame = pd.DataFrame(
        {"y": np.random.default_rng(8).poisson(np.exp(1 + 0.2 * x)), "x": x},
        index=dates,
    )
    result = cp.InterruptedTimeSeries(
        frame,
        dates[30],
        formula="y ~ 1 + x",
        model=PyMCForecastModel(
            count_model,
            forecaster_kwargs=dict(fast_sample_kwargs),
            num_samples=50,
            random_seed=42,
        ),
    ).fit()
    posterior = result.model.idata.posterior
    for design, prediction, future in (
        (result.pre_design, result.result.predictions_pre, False),
        (result.post_design, result.result.predictions_post, True),
    ):
        eta = xr.dot(
            posterior["beta"],
            design["X"].rename({"coeffs": "covariate"}),
            dim="covariate",
        ).transpose("chain", "draw", "obs_ind")
        expected = np.exp(eta.values)
        np.testing.assert_allclose(prediction.isel(treated_units=0), expected)
        full = result.model.predict(design["X"], out_of_sample=future)
        assert full.posterior_predictive.mu.dims == (
            "chain",
            "draw",
            "obs_ind",
            "treated_units",
        )
        assert full.posterior_predictive.mu.name == "mu"
        noisy = full.posterior_predictive.y_hat.isel(treated_units=0).values
        assert not np.allclose(noisy, expected)
    xr.testing.assert_allclose(
        result.result.impact_post,
        (
            result.post_design["y"].isel(treated_units=0)
            - result.result.predictions_post.isel(treated_units=0)
        ).transpose("chain", "draw", "obs_ind"),
    )


@pytest.mark.integration
def test_post_period_outcomes_do_not_change_forecasts(its_data, forecast_result):
    """Changing comparison outcomes changes impacts, never the fitted posterior or counterfactual."""
    frame, treatment_time = its_data
    perturbed = frame.copy()
    perturbed.loc[perturbed.index >= treatment_time, "y"] += 1_000_000
    result = cp.InterruptedTimeSeries(
        perturbed,
        treatment_time,
        formula="y ~ 1 + t",
        model=make_forecast_model(),
    ).fit()
    xr.testing.assert_equal(
        result.model.idata.posterior, forecast_result.model.idata.posterior
    )
    xr.testing.assert_equal(
        result.result.predictions_pre, forecast_result.result.predictions_pre
    )
    xr.testing.assert_equal(
        result.result.predictions_post, forecast_result.result.predictions_post
    )
    np.testing.assert_allclose(
        result.result.impact_post - forecast_result.result.impact_post, 1_000_000
    )


@pytest.mark.integration
def test_markov_forecast_continues_terminal_posterior_state():
    """AR forecasts obey their transition from each shared posterior terminal state, with fresh innovations."""

    def ar_model(covariates, data=None):
        h = pymc_forecast.Horizon.from_data(covariates, data)
        ar = pymc_forecast.markov_series(
            h, "ar", 0.0, lambda previous: pm.Normal.dist(0.8 * previous, 0.2)
        )
        pymc_forecast.predict(
            h, pm.Normal.dist(0, 0.1), 5 + ar, expected_observation=5 + ar
        )

    dates = pd.date_range("2020-01-01", periods=32, freq="D")
    frame = pd.DataFrame({"y": 5 + np.linspace(0, 4.8, len(dates))}, index=dates)
    result = cp.InterruptedTimeSeries(
        frame,
        dates[20],
        formula="y ~ 0",
        model=PyMCForecastModel(
            ar_model,
            forecaster_kwargs=dict(fast_sample_kwargs),
            num_samples=400,
            random_seed=42,
        ),
    ).fit()
    terminal = result.model.idata.posterior["ar"].isel(time=-1).values
    future = result.result.predictions_post.isel(treated_units=0).values - 5
    previous = np.concatenate([terminal[..., None], future[..., :-1]], axis=-1)
    innovations = future - 0.8 * previous
    assert abs(innovations.mean()) < 0.03
    assert innovations.std() == pytest.approx(0.2, rel=0.1)


def _design_arrays(n_units: int = 1):
    obs_ind = pd.date_range("2020-01-01", periods=10, freq="D")
    X = xr.DataArray(
        np.random.default_rng(0).normal(size=(10, 1)),
        dims=["obs_ind", "coeffs"],
        coords={"obs_ind": obs_ind, "coeffs": ["x"]},
    )
    y = xr.DataArray(
        np.random.default_rng(1).normal(size=(10, n_units)),
        dims=["obs_ind", "treated_units"],
        coords={
            "obs_ind": obs_ind,
            "treated_units": [f"unit_{i}" for i in range(n_units)],
        },
    )
    return X, y


def test_multiple_treated_units_rejected():
    X, y = _design_arrays(n_units=2)
    with pytest.raises(ValueError, match="single treated unit"):
        make_forecast_model().fit(X, y)


def test_predict_before_fit_raises():
    with pytest.raises(RuntimeError, match="has not been fit"):
        make_forecast_model().predict(_design_arrays()[0])


def test_adapter_resolution_and_gating():
    """make_model_adapter wraps the model and experiments must opt in."""
    model = make_forecast_model()
    adapter = make_model_adapter(
        model,
        default_model_class=None,
        supports_bayes=True,
        supports_ols=True,
        supports_pymc_forecast=True,
    )
    assert isinstance(adapter, PyMCForecastAdapter)
    assert adapter.is_bayesian
    assert not adapter.is_ols
    assert adapter.supports_idata
    assert adapter.model is model
    with pytest.raises(ValueError, match="pymc-forecast models not supported"):
        make_model_adapter(
            model,
            default_model_class=None,
            supports_bayes=True,
            supports_ols=True,
            supports_pymc_forecast=False,
        )


def test_unfit_adapter_has_no_idata_or_coefficients():
    adapter = make_model_adapter(
        make_forecast_model(),
        default_model_class=None,
        supports_bayes=True,
        supports_ols=True,
        supports_pymc_forecast=True,
    )
    assert adapter.supports_idata
    assert adapter.idata is None
    with pytest.raises(RuntimeError, match="has not been fit"):
        adapter.require_idata()
    with pytest.raises(NotImplementedError, match="design-matrix coefficients"):
        adapter.coefficients()


def test_print_coefficients_before_fit_raises():
    with pytest.raises(RuntimeError, match="has not been fit"):
        make_forecast_model().print_coefficients([])


def test_print_coefficients_without_scalar_parameters(capsys):
    """Time-varying forecasting latents do not require scalar parameters."""
    model = make_forecast_model()
    posterior = xr.Dataset({"latent": (("chain", "draw", "time"), np.ones((1, 2, 3)))})
    model.idata = xr.DataTree.from_dict({"posterior": posterior})

    model.print_coefficients([])

    assert capsys.readouterr().out == (
        "Model parameters:\n  (no scalar parameters in posterior)\n"
    )


def test_print_coefficients_skips_non_scalar_parameters(capsys):
    """Only scalar posterior variables are reported as model parameters."""
    model = make_forecast_model()
    posterior = xr.Dataset(
        {
            "sigma": (("chain", "draw"), np.full((1, 2), 1.23456)),
            "latent": (("chain", "draw", "time"), np.ones((1, 2, 3))),
        }
    )
    model.idata = xr.DataTree.from_dict({"posterior": posterior})

    model.print_coefficients([], round_to=3)

    output = capsys.readouterr().out
    assert "sigma" in output
    assert "1.23" in output
    assert "latent" not in output


def test_print_coefficients_reports_hdi_not_quantiles(capsys):
    """The printed HDI is the highest-density interval, not equal-tailed."""
    model = make_forecast_model()
    draws = np.random.default_rng(0).exponential(1.0, size=(2, 1000))
    posterior = xr.Dataset({"sigma": (("chain", "draw"), draws)})
    model.idata = xr.DataTree.from_dict({"posterior": posterior})

    model.print_coefficients([], round_to=3)

    lower, upper = hdi_bounds(posterior["sigma"], prob=HDI_PROB)
    expected = (
        f"{HDI_PROB * 100:.0f}% HDI "
        f"[{round_num(float(lower), 3)}, {round_num(float(upper), 3)}]"
    )
    assert expected in capsys.readouterr().out


@pytest.mark.integration
def test_three_period_design(its_data):
    """treatment_end_time splitting works on the forecast backend's output."""
    df, treatment_time = its_data
    result = cp.InterruptedTimeSeries(
        df,
        treatment_time,
        formula="y ~ 1 + t",
        model=make_fast_forecast_model(),
        treatment_end_time=df.index[85],
    ).fit()
    # Three-period views are derived on demand from the fitted bundle.
    slices = result._period_slices(result.result)
    assert slices["intervention_pred"].sizes["obs_ind"] == 15
    assert slices["post_intervention_pred"].sizes["obs_ind"] == 15
    summary = result.effect_summary(period="comparison")
    assert "persistence" in summary.text


def test_statespace_models_rejected():
    """Statespace backends lack a noise-free latent (pymc-forecast#50)."""
    with pytest.raises(NotImplementedError, match="pymc-forecast/issues/50"):
        PyMCForecastModel(linear_model, forecaster=pymc_forecast.StatespaceForecaster)


def test_statespace_model_instances_rejected():
    """The StatespaceModel branch cannot silently use noisy predictions."""

    class UnsupportedStatespaceModel(pymc_forecast.StatespaceModel):
        def statespace(self, data, covariates):
            raise AssertionError(
                "The rejection guard must run before model construction."
            )

        def priors(self, ss_mod, data, covariates):
            raise AssertionError(
                "The rejection guard must run before model construction."
            )

    with pytest.raises(NotImplementedError, match="pymc-forecast/issues/50"):
        PyMCForecastModel(UnsupportedStatespaceModel())


def test_clone_returns_unfitted_copy_with_same_config():
    """clone_model dispatches to _clone; the copy is unfitted but identically
    configured, so sensitivity checks can refit the same model spec."""
    from causalpy.checks.base import clone_model

    model = make_forecast_model()
    cloned = clone_model(model)
    assert isinstance(cloned, PyMCForecastModel)
    assert cloned is not model
    assert cloned.model_fn is model.model_fn
    assert cloned.forecaster_cls is model.forecaster_cls
    assert cloned.forecaster_kwargs == model.forecaster_kwargs
    assert cloned.forecaster is not model.forecaster
    assert cloned.num_samples == model.num_samples
    assert cloned.random_seed == model.random_seed
    assert cloned.idata is None


def test_fit_produces_datatree_with_posterior():
    """fit() wraps the thinned posterior subsample as a DataTree."""
    model = make_forecast_model()
    posterior = xr.Dataset(
        {
            "beta": (("chain", "draw", "coeffs"), np.ones((1, 2, 1))),
            "sigma": (("chain", "draw"), np.ones((1, 2))),
        },
        coords={"coeffs": ["x"]},
    )

    class FakeForecaster:
        def fit(self, *args, **kwargs):
            return None

        def draw_posterior(self, n, random_seed=None):
            assert n == model.num_samples
            return posterior

    model.forecaster = FakeForecaster()
    X, y = _design_arrays()
    idata = model.fit(X, y)

    assert isinstance(idata, xr.DataTree)
    assert "posterior" in idata
    assert model.idata is idata
    assert set(idata["posterior"].to_dataset().data_vars) == {"beta", "sigma"}


def test_to_inference_data_yields_datatree_posterior_predictive():
    """_to_inference_data returns a DataTree with a posterior_predictive group."""
    model = make_forecast_model()
    model._treated_units = ["unit_0"]
    obs_ind = pd.date_range("2020-01-01", periods=3, freq="D").to_numpy()
    mu = xr.DataArray(np.ones((1, 2, 3)), dims=("chain", "draw", "obs_ind"))
    y_hat = mu.copy()

    out = model._to_inference_data(mu, y_hat, obs_ind)

    assert isinstance(out, xr.DataTree)
    assert "posterior_predictive" in out
    pp = out["posterior_predictive"]
    assert "mu" in pp and "y_hat" in pp
    assert pp["mu"].dims == ("chain", "draw", "obs_ind", "treated_units")
    np.testing.assert_array_equal(
        pp["mu"].coords["obs_ind"].values.astype("datetime64[ns]"),
        obs_ind.astype("datetime64[ns]"),
    )


def test_to_inference_data_renames_series_dimension():
    """Upstream multi-series predictions retain their unit coordinate."""
    model = make_forecast_model()
    obs_ind = pd.date_range("2020-01-01", periods=3, freq="D").to_numpy()
    samples = xr.DataArray(
        np.ones((1, 2, 3, 2)),
        dims=("chain", "draw", "obs_ind", "series"),
        coords={"series": ["unit_a", "unit_b"]},
    )

    out = model._to_inference_data(samples, samples.copy(), obs_ind)

    pp = out["posterior_predictive"]
    assert pp["mu"].dims == ("chain", "draw", "obs_ind", "treated_units")
    assert list(pp["mu"].treated_units.values) == ["unit_a", "unit_b"]


@pytest.mark.integration
def test_fit_idata_exposes_full_fit_result(forecast_result):
    """fit_idata is the full NUTS result; idata is the prediction posterior.

    This fixture sets num_samples, so idata is the thinned subset.
    """
    model = forecast_result.model
    full = model.fit_idata
    assert isinstance(full, xr.DataTree)
    assert hasattr(full, "sample_stats")
    assert full.posterior.sizes["draw"] == sample_kwargs["draws"]
    thinned = forecast_result.idata
    assert thinned.posterior.sizes["chain"] == 1
    assert thinned.posterior.sizes["draw"] == model.num_samples

    with pytest.raises(RuntimeError, match="has not been fit"):
        _ = make_forecast_model().fit_idata


@pytest.mark.integration
class TestPlaceboInTime:
    """PlaceboInTime accepts the forecast backend and refits it via _clone."""

    def test_validate_accepts_forecast_backend(self, forecast_result):
        cp.checks.PlaceboInTime(n_folds=2).validate(forecast_result)

    def test_placebo_run_clones_and_refits(self, its_data, forecast_result):
        from causalpy.checks.base import clone_model

        df, _ = its_data
        base_model = make_fast_forecast_model()

        def factory(data, treatment_time):
            return cp.InterruptedTimeSeries(
                data,
                treatment_time,
                formula="y ~ 1 + t",
                model=clone_model(base_model),
            ).fit()

        # ``n_folds=1`` is forced by this fixture's geometry, not by convenience: the intervention window is 29 daily observations (``dates[70]`` through ``dates[99]``), so a fold is only eligible when at least 29 pre-treatment rows precede its pseudo treatment time. Two sequential folds would sit at ``dates[12]`` and ``dates[41]``, and the first is skipped as ``insufficient_pre_period``, so the fixture can never admit two eligible sequential folds. This test is about PlaceboInTime accepting and refitting the forecast backend, so one fitted fold exercises it fully; do not raise ``n_folds`` here.
        check = cp.checks.PlaceboInTime(
            n_folds=1,
            experiment_factory=factory,
            sample_kwargs=dict(fast_sample_kwargs),
            random_seed=42,
        )
        result = check.run(forecast_result)
        assert len(result.metadata["fold_results"]) == 1
        for fold in result.metadata["fold_results"]:
            fold_model = fold.experiment.model
            assert isinstance(fold_model, PyMCForecastModel)
            assert fold_model is not base_model
            assert fold_model.idata is not None

    def test_placebo_context_factory_clones_forecast_model(
        self, its_data, forecast_result
    ):
        """The PipelineContext factory path preserves the forecast backend."""
        df, treatment_time = its_data
        configured_model = make_fast_forecast_model()
        context = cp.PipelineContext(data=df)
        context.experiment = forecast_result
        context.experiment_config = {
            "method": cp.InterruptedTimeSeries,
            "treatment_time": treatment_time,
            "formula": "y ~ 1 + t",
            "model": configured_model,
        }

        check = cp.checks.PlaceboInTime(
            n_folds=1,
            sample_kwargs=dict(fast_sample_kwargs),
            random_seed=42,
        )
        result = check.run(forecast_result, context)
        fold_model = result.metadata["fold_results"][0].experiment.model
        assert isinstance(fold_model, PyMCForecastModel)
        assert fold_model is not configured_model
        assert fold_model.idata is not None


def test_pymc_forecast_03_prediction_schema_contract():
    """The optional extra's pinned 0.3 schema matches adapter consumption."""
    assert version("pymc-forecast").startswith("0.4.")
    assert {
        "OBS_VAR": pymc_forecast.OBS_VAR,
        "MU_VAR": pymc_forecast.MU_VAR,
        "FORECAST_VAR": pymc_forecast.FORECAST_VAR,
        "MU_FORECAST_VAR": pymc_forecast.MU_FORECAST_VAR,
        "EXPECTED_OBSERVATION_VAR": pymc_forecast.EXPECTED_OBSERVATION_VAR,
        "EXPECTED_OBSERVATION_FORECAST_VAR": pymc_forecast.EXPECTED_OBSERVATION_FORECAST_VAR,
        "TIME_DIM": pymc_forecast.TIME_DIM,
        "FUTURE_DIM": pymc_forecast.FUTURE_DIM,
    } == {
        "OBS_VAR": "obs",
        "MU_VAR": "mu",
        "FORECAST_VAR": "forecast",
        "MU_FORECAST_VAR": "mu_future",
        "EXPECTED_OBSERVATION_VAR": "expected_observation",
        "EXPECTED_OBSERVATION_FORECAST_VAR": "expected_observation_future",
        "TIME_DIM": "time",
        "FUTURE_DIM": "time_future",
    }
    assert callable(pymc_forecast.prediction_samples)


def test_default_forecaster_is_hmc(forecast_result):
    """The default backend executes the documented HMC forecaster."""
    assert isinstance(forecast_result.model.forecaster, pymc_forecast.HMCForecaster)


def test_default_hmc_resolves_chains_from_cores_and_predicts_with_every_draw(
    its_data, monkeypatch
):
    """PyMC resolves chains at fit time and both predictions use the full posterior."""
    sample = pm.sample
    seen = {}

    def record_sample_arguments(**kwargs):
        seen.update(kwargs)
        return sample(**kwargs)

    monkeypatch.setattr(pm, "sample", record_sample_arguments)
    model = PyMCForecastModel(
        linear_model,
        forecaster_kwargs={"draws": 10, "tune": 10, "sample_kwargs": {"cores": 1}},
        random_seed=42,
    )._clone()
    data, treatment_time = its_data
    experiment = cp.InterruptedTimeSeries(
        data, treatment_time, formula="y ~ 1 + t", model=model
    ).fit()

    assert seen["chains"] is None
    assert seen["cores"] == 1
    posterior = model.fit_idata.posterior.to_dataset()
    assert posterior.sizes["chain"] == 2
    assert posterior.sizes["draw"] == 10
    xr.testing.assert_identical(model.idata.posterior.to_dataset(), posterior)
    for predictions in (
        experiment.result.predictions_pre,
        experiment.result.predictions_post,
    ):
        xr.testing.assert_identical(predictions.chain, posterior.chain)
        xr.testing.assert_identical(predictions.draw, posterior.draw)


def test_caller_supplied_chains_are_kept():
    """An explicit chain count is not replaced by the resolved default."""
    model = PyMCForecastModel(
        linear_model, forecaster_kwargs={"chains": 1, "draws": 10}
    )
    assert model.forecaster._chains == 1
    assert model.forecaster_kwargs["chains"] == 1


def test_custom_hmc_forecaster_keeps_its_constructor_defaults():
    """A custom class can configure HMC without exposing a chains argument."""

    class CustomHMCForecaster(pymc_forecast.HMCForecaster):
        def __init__(self, model_fn, *, random_seed=None):
            super().__init__(model_fn, chains=1, random_seed=random_seed)

    model = PyMCForecastModel(linear_model, forecaster=CustomHMCForecaster)
    assert model.forecaster._chains == 1
    assert model._clone().forecaster._chains == 1


def test_non_hmc_forecaster_does_not_receive_chains():
    """ADVI has no chain count; do not pass the HMC override to it."""
    model = PyMCForecastModel(
        linear_model,
        forecaster=pymc_forecast.Forecaster,
        forecaster_kwargs={"num_steps": 10},
    )
    assert "chains" not in model.forecaster_kwargs


@pytest.mark.integration
@pytest.mark.parametrize(
    ("forecaster", "forecaster_kwargs"),
    [
        pytest.param(
            pymc_forecast.Forecaster,
            {"num_steps": 1_000, "progressbar": False},
            id="advi",
        ),
        pytest.param(
            pymc_forecast.PathfinderForecaster,
            {
                "pathfinder_kwargs": {
                    "num_paths": 1,
                    "num_draws": 50,
                    "num_draws_per_path": 50,
                    "num_elbo_draws": 5,
                    "parallel": False,
                },
                "progressbar": False,
            },
            id="pathfinder",
        ),
    ],
)
def test_approximate_forecasters_fit_and_predict_canonical_containers(
    its_data, forecaster, forecaster_kwargs
):
    """ADVI and Pathfinder retain full fitted DataTrees and emit canonical
    prediction DataArrays without making an accuracy claim."""
    df, treatment_time = its_data
    num_samples = 10
    result = cp.InterruptedTimeSeries(
        df,
        treatment_time,
        formula="y ~ 1 + t",
        model=PyMCForecastModel(
            linear_model,
            forecaster=forecaster,
            forecaster_kwargs=forecaster_kwargs,
            num_samples=num_samples,
            random_seed=42,
        ),
    ).fit()

    model = result.model
    assert isinstance(model.forecaster, forecaster)
    assert model.forecaster.is_fitted
    assert isinstance(model.idata, xr.DataTree)
    assert model.idata.posterior.sizes["draw"] == num_samples
    if forecaster is pymc_forecast.Forecaster:
        with pytest.raises(AttributeError, match="does not retain a full DataTree"):
            _ = model.fit_idata
    else:
        assert isinstance(model.fit_idata, xr.DataTree)
    assert list(result.result.score.index) == ["unit_0_r2", "unit_0_r2_std"]
    for pred, expected_index in (
        (result.result.predictions_pre, result.datapre.index),
        (result.result.predictions_post, result.datapost.index),
    ):
        assert isinstance(pred, xr.DataArray)
        assert pred.name == "mu"
        assert pred.dims == ("chain", "draw", "obs_ind", "treated_units")
        pd.testing.assert_index_equal(
            pd.Index(pred.obs_ind.values), expected_index, check_names=False
        )


def test_sampling_diagnostics_use_full_forecast_fit_including_latents():
    """Predictive thinning must not hide bad full-chain latent diagnostics."""
    from types import SimpleNamespace

    from causalpy.experiments.model_adapter import PyMCModelAdapter

    rng = np.random.default_rng(123)
    latent = rng.normal(size=(2, 80, 5))
    latent[1, :, -1] += 10
    posterior = xr.Dataset(
        {
            "beta": (("chain", "draw"), rng.normal(size=(2, 80))),
            "latent": (("chain", "draw", "time"), latent),
        }
    )
    full = xr.DataTree.from_dict(
        {
            "posterior": posterior,
            "sample_stats": xr.Dataset(
                {"diverging": (("chain", "draw"), np.ones((2, 80), dtype=bool))}
            ),
        }
    )
    model = make_forecast_model()
    model.idata = xr.DataTree.from_dict(
        {"posterior": posterior[["beta"]].isel(chain=slice(0, 1), draw=slice(0, 8))}
    )
    model.forecaster = SimpleNamespace(idata=full)
    native_model = cp.pymc_models.LinearRegression()
    native_model.idata = full

    diagnostics = PyMCForecastAdapter(model).sampling_diagnostics()

    assert diagnostics == PyMCModelAdapter(native_model).sampling_diagnostics()
    assert diagnostics["divergences"] == 160
    assert diagnostics["max_rhat"] > 1.1
    assert diagnostics["diagnostics_status"] == "available"
    assert model.idata.posterior.sizes["chain"] == 1
    assert model.idata.posterior.sizes["draw"] == 8
    assert "latent" not in model.idata.posterior


@pytest.mark.parametrize("fitted_without_full_result", [False, True])
def test_forecast_sampling_diagnostics_unavailable(fitted_without_full_result):
    """Unfitted and variational backends do not report zero divergences."""
    from types import SimpleNamespace

    model = make_forecast_model()
    if fitted_without_full_result:
        model.idata = xr.DataTree.from_dict({"posterior": xr.Dataset()})
        model.forecaster = SimpleNamespace()
    diagnostics = PyMCForecastAdapter(model).sampling_diagnostics()
    assert diagnostics["diagnostics_status"] == "unavailable"
    assert diagnostics["diagnostics_reason"]
    assert all(
        diagnostics[key] is None for key in ("divergences", "max_rhat", "min_bulk_ess")
    )


@pytest.mark.integration
def test_scheduled_descriptive_forecast_placebos_use_template_without_refitting_final(
    its_data, forecast_result, monkeypatch
):
    """The public context path clones budgeted templates and isolates fold training."""
    import arviz as az

    df, treatment_time = its_data
    dates = [df.index[30], df.index[45]]
    template = make_fast_forecast_model()
    final_idata = forecast_result.model.fit_idata
    final_predictive = forecast_result.model.idata
    clone_calls = []
    original_clone = PyMCForecastModel._clone

    def record_clone(self):
        clone_calls.append((self, self.random_seed))
        return original_clone(self)

    monkeypatch.setattr(PyMCForecastModel, "_clone", record_clone)
    context = cp.PipelineContext(
        data=df,
        experiment=forecast_result,
        experiment_config={
            "method": cp.InterruptedTimeSeries,
            "treatment_time": treatment_time,
            "formula": "y ~ 1 + t",
            "model": template,
        },
    )
    check = cp.checks.PlaceboInTime(
        n_folds=2,
        treatment_times=dates,
        min_training_rows=30,
        intervention_length=pd.Timedelta(days=7),
        comparison_frequency="D",
        calibrate=False,
        random_seed=987,
        make_figures=False,
    )

    result = check.run(forecast_result, context=context)

    assert result.passed is None
    assert result.table["status"].tolist() == ["completed", "completed"]
    assert result.table["n_training"].tolist() == [30, 45]
    assert result.table["n_comparison"].tolist() == [7, 7]
    assert result.metadata["descriptive_summary"]["n_completed"] == 2
    assert clone_calls == [(template, 987), (template, 988)]
    assert template.idata is None
    assert template.random_seed == 42
    assert forecast_result.model.fit_idata is final_idata
    assert forecast_result.model.idata is final_predictive
    fold_models = []
    for position, fold in enumerate(result.metadata["fold_results"]):
        experiment = fold.experiment
        model = experiment.model
        fold_models.append(model)
        assert model is not template and model is not forecast_result.model
        assert model.random_seed == 987 + position
        assert model.forecaster_kwargs == template.forecaster_kwargs
        assert model.idata.posterior.sizes["draw"] == 50
        assert model.fit_idata.posterior.sizes["draw"] == fast_sample_kwargs["draws"]
        assert model.fit_idata.posterior.sizes["chain"] == 2
        pd.testing.assert_index_equal(
            experiment.datapre.index,
            df.loc[df.index < dates[position]].index,
            check_names=False,
        )
        assert experiment.datapost.index.max() == dates[position] + pd.Timedelta(days=6)
        assert experiment.datapost.index.max() < treatment_time
        np.testing.assert_array_equal(
            model.forecaster._data.values.ravel(), experiment.datapre["y"].values
        )
        diagnostics = result.table.iloc[position]
        full_rhat = az.rhat(model.fit_idata.posterior.to_dataset(), method="rank")
        full_ess = az.ess(model.fit_idata.posterior.to_dataset(), method="bulk")
        assert diagnostics["divergences"] == int(
            model.fit_idata.sample_stats.diverging.sum()
        )
        assert diagnostics["max_rhat"] == pytest.approx(
            max(float(variable.max()) for variable in full_rhat.data_vars.values())
        )
        assert diagnostics["min_bulk_ess"] == pytest.approx(
            min(float(variable.min()) for variable in full_ess.data_vars.values())
        )
        assert diagnostics["diagnostics_status"] == "available"
    assert fold_models[0] is not fold_models[1]


def test_forecast_predictive_display_preserves_expectation_summary(forecast_result):
    """Actual forecast outcomes support pre/post predictive bands without changing estimands."""
    experiment = forecast_result
    stored = experiment.result
    summary = experiment.effect_summary().table.copy()
    assert experiment.get_plot_data().attrs["quantity"] == "conditional response mean"
    fig, _ = experiment.plot(show=False)
    assert "may retain state innovations" in " ".join(fig.texts[0].get_text().split())
    plt.close(fig)
    frame = experiment.get_plot_data(response_type="prediction", hdi_prob=0.5)
    assert frame.index.equals(experiment.data.index)
    assert frame.filter(like="hdi").notna().all().all()
    fig, axes = experiment.plot(response_type="prediction", ci_prob=0.5, show=False)
    assert axes[1].get_title() == "Gap from possible untreated outcome"
    assert experiment.result is stored
    pd.testing.assert_frame_equal(experiment.effect_summary().table, summary)
    plt.close(fig)
