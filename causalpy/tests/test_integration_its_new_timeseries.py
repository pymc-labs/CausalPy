#   Copyright 2025 - 2026 The PyMC Labs Developers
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
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from matplotlib import pyplot as plt

import causalpy as cp


@pytest.mark.integration
def test_its_with_bsts_model(mock_pymc_sample):
    """InterruptedTimeSeries integration using BayesianBasisExpansionTimeSeries."""
    # Not a recovery: mock_pymc_sample keeps this fit off the PR NUTS path.
    pytest.importorskip(
        "pymc_marketing", reason="pymc-marketing optional for default BSTS components"
    )
    # Prepare data
    df = (
        cp.load_data("its")
        .assign(date=lambda x: pd.to_datetime(x["date"]))
        .set_index("date")
        .rename(columns={"y": "y"})
    )
    treatment_time = pd.to_datetime("2017-01-01")

    # Keep test fast
    sample_kwargs = {
        "chains": 1,
        "draws": 60,
        "tune": 30,
        "progressbar": False,
        "random_seed": 123,
    }

    model = cp.pymc_models.BayesianBasisExpansionTimeSeries(
        n_order=2, n_changepoints_trend=5, sample_kwargs=sample_kwargs
    )

    # Simple formula (intercept only) avoids exogenous regressors if desired
    # but we still pass it through patsy for consistency with the experiment
    result = cp.InterruptedTimeSeries(
        data=df[["y"]],
        treatment_time=treatment_time,
        formula="y ~ 1",
        model=model,
    ).fit()

    # Basic checks
    assert isinstance(result, cp.InterruptedTimeSeries)
    assert isinstance(result.idata, xr.DataTree)

    # Plot and plot data
    fig, ax = result.plot()
    assert isinstance(fig, plt.Figure)
    assert isinstance(ax, np.ndarray)

    plot_data = result.get_plot_data()
    assert isinstance(plot_data, pd.DataFrame)
    expected_columns = {
        "prediction",
        "pred_hdi_lower_94",
        "pred_hdi_upper_94",
        "impact",
        "impact_hdi_lower_94",
        "impact_hdi_upper_94",
    }
    assert expected_columns.issubset(set(plot_data.columns))


@pytest.mark.integration
def test_its_with_state_space_model(mock_pymc_sample):
    """InterruptedTimeSeries integration using StateSpaceTimeSeries.

    Skips when pymc-extras is not installed.
    """
    # Not a recovery: mock_pymc_sample keeps this fit off the PR NUTS path.
    # Skip if pymc-extras is not available
    try:
        from pymc_extras.statespace import structural  # noqa: F401
    except ImportError:
        pytest.skip("pymc-extras is required for StateSpaceTimeSeries tests")

    # Synthetic data: short daily series for speed
    rng = np.random.default_rng(seed=42)
    dates = pd.date_range(start="2020-01-01", periods=80, freq="D")
    trend = np.linspace(0, 1.0, len(dates))
    season = 0.5 * np.sin(2 * np.pi * dates.dayofyear.to_numpy() / 7)
    noise = rng.normal(0, 0.2, len(dates))
    y = trend + season + noise
    df = pd.DataFrame({"y": y}, index=dates)

    treatment_time = dates[50]

    sample_kwargs = {
        "chains": 1,
        "draws": 40,
        "tune": 20,
        "progressbar": False,
        "random_seed": 7,
    }

    model = cp.pymc_models.StateSpaceTimeSeries(
        level_order=2,
        seasonal_length=7,
        sample_kwargs=sample_kwargs,
        mode="FAST_COMPILE",
    )

    result = cp.InterruptedTimeSeries(
        data=df[["y"]],
        treatment_time=treatment_time,
        formula="y ~ 1",
        model=model,
    ).fit()

    assert isinstance(result, cp.InterruptedTimeSeries)
    assert isinstance(result.idata, xr.DataTree)

    # In-sample predictions should be available
    fig, ax = result.plot()
    assert isinstance(fig, plt.Figure)
    assert isinstance(ax, np.ndarray)

    assert ax[1].get_title() == "Gap from simulated observation"
    note = " ".join(fig.texts[0].get_text().split())
    assert "simulated observations" in note
    assert "excludes observation noise" not in note
    plt.close(fig)
    for method in (result.plot, result.get_plot_data):
        with pytest.raises(ValueError, match="separate expected response"):
            method(response_type="expectation")
        with pytest.raises(ValueError, match="unsupported"):
            method(response_type="prediction")

    # Plot data should include expected columns
    plot_data = result.get_plot_data()
    assert plot_data.attrs["response_type"] == "simulated_observation"
    assert plot_data.attrs["effect_quantity"] == "observed minus simulated observation"
    assert isinstance(plot_data, pd.DataFrame)
    expected_columns = {
        "prediction",
        "pred_hdi_lower_94",
        "pred_hdi_upper_94",
        "impact",
        "impact_hdi_lower_94",
        "impact_hdi_upper_94",
    }
    assert expected_columns.issubset(set(plot_data.columns))


@pytest.mark.integration
def test_state_space_predict_and_score(mock_pymc_sample):
    """Test StateSpaceTimeSeries predict and score methods directly."""
    # Not a recovery: mock_pymc_sample keeps this fit off the PR NUTS path.
    # Skip if pymc-extras is not available
    try:
        from pymc_extras.statespace import structural  # noqa: F401
    except ImportError:
        pytest.skip("pymc-extras is required for StateSpaceTimeSeries tests")

    # Create simple synthetic data
    rng = np.random.default_rng(seed=42)
    dates = pd.date_range(start="2020-01-01", periods=60, freq="D")
    trend = np.linspace(0, 1.0, len(dates))
    season = 0.5 * np.sin(2 * np.pi * dates.dayofyear.to_numpy() / 7)
    noise = rng.normal(0, 0.1, len(dates))
    y = np.asarray(trend + season + noise)

    # Split into train/test
    train_dates = dates[:50]
    test_dates = dates[50:]
    y_train = xr.DataArray(
        y[:50, np.newaxis],
        dims=["obs_ind", "treated_units"],
        coords={"obs_ind": train_dates, "treated_units": ["unit_0"]},
    )
    X_train = xr.DataArray(
        np.zeros((len(train_dates), 0)),
        dims=["obs_ind", "coeffs"],
        coords={"obs_ind": train_dates, "coeffs": []},
    )
    X_test = xr.DataArray(
        np.zeros((len(test_dates), 0)),
        dims=["obs_ind", "coeffs"],
        coords={"obs_ind": test_dates, "coeffs": []},
    )

    sample_kwargs = {
        "chains": 1,
        "draws": 40,
        "tune": 20,
        "progressbar": False,
        "random_seed": 7,
    }

    model = cp.pymc_models.StateSpaceTimeSeries(
        level_order=2,
        seasonal_length=7,
        sample_kwargs=sample_kwargs,
        mode="FAST_COMPILE",
    )

    # Fit the model.
    model.fit(X=X_train, y=y_train)

    # Test in-sample prediction.
    pred_in_sample = model.predict(X=X_train, out_of_sample=False)
    assert isinstance(pred_in_sample, xr.DataTree)
    assert "posterior_predictive" in pred_in_sample
    in_sample_pp = pred_in_sample["posterior_predictive"].to_dataset()
    assert {"y_hat", "mu"} <= set(in_sample_pp.data_vars)
    np.testing.assert_array_equal(
        in_sample_pp.coords["obs_ind"].values, X_train.coords["obs_ind"].values
    )

    # Test out-of-sample prediction with the target datetime coordinates.
    pred_out_of_sample = model.predict(X=X_test, out_of_sample=True)
    assert isinstance(pred_out_of_sample, xr.DataTree)
    assert "posterior_predictive" in pred_out_of_sample
    posterior_predictive = pred_out_of_sample["posterior_predictive"].to_dataset()
    assert "y_hat" in posterior_predictive
    np.testing.assert_array_equal(
        posterior_predictive.coords["obs_ind"].values, X_test.coords["obs_ind"].values
    )

    score = model.score(X=X_train, y=y_train)
    assert isinstance(score, pd.Series)
    assert "unit_0_r2" in score.index
    assert "unit_0_r2_std" in score.index

    # Predict before fit raises
    unfitted_model = cp.pymc_models.StateSpaceTimeSeries(
        level_order=2,
        seasonal_length=7,
        sample_kwargs=sample_kwargs,
        mode="FAST_COMPILE",
    )
    with pytest.raises(RuntimeError, match="Model must be fit before"):
        unfitted_model.predict(X=None)


@pytest.mark.integration
@pytest.mark.nightly
def test_its_with_state_space_covariates(mock_pymc_sample):
    """ITS + StateSpaceTimeSeries with exogenous covariates end to end."""
    try:
        from pymc_extras.statespace import structural  # noqa: F401
    except ImportError:
        pytest.skip("pymc-extras is required for StateSpaceTimeSeries tests")

    rng = np.random.default_rng(seed=42)
    n = 100
    dates = pd.date_range(start="2020-01-01", periods=n, freq="D")
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    season = 0.5 * np.sin(2 * np.pi * dates.dayofyear / 7)
    y = 5 + 0.05 * np.arange(n) + season + 2.0 * x1 - 1.5 * x2 + rng.normal(0, 0.3, n)
    df = pd.DataFrame({"y": y, "x1": x1, "x2": x2}, index=dates)

    model = cp.pymc_models.StateSpaceTimeSeries(
        level_order=2,
        seasonal_length=7,
        sample_kwargs={
            "chains": 1,
            "draws": 100,
            "tune": 100,
            "progressbar": False,
            "random_seed": 7,
        },
    )

    # patsy adds an Intercept column; the model drops it with a warning
    with pytest.warns(UserWarning, match="Dropping the 'Intercept' column"):
        result = cp.InterruptedTimeSeries(
            data=df,
            treatment_time=dates[80],
            formula="y ~ 1 + x1 + x2",
            model=model,
        ).fit()

    # Covariates entered the model: beta_exog exists with the right coords.
    # No posterior-accuracy assertions here: mock_pymc_sample replaces
    # pm.sample, so draws come from the prior. The fixture is requested
    # explicitly so the mock also applies when this slow test runs in its
    # own process (make test-nightly / nightly workflow). Numerical recovery is
    # exercised outside the test suite.
    assert "beta_exog" in result.idata.posterior
    assert list(result.idata.posterior["beta_exog"].coords["state_exog"].values) == [
        "x1",
        "x2",
    ]

    # Counterfactual and impact have the post-period shape and finite values
    n_post = n - 80
    assert result.result.impact_post.sizes["obs_ind"] == n_post
    assert np.isfinite(result.result.impact_post.values).all()


@pytest.mark.integration
@pytest.mark.nightly
def test_its_with_state_space_variable_selection(mock_pymc_sample):
    """ITS + StateSpaceTimeSeries with spike-and-slab covariate selection.

    Structure-only assertions: the requested mock makes posterior values prior draws.
    """
    try:
        from pymc_extras.statespace import structural  # noqa: F401
    except ImportError:
        pytest.skip("pymc-extras is required for StateSpaceTimeSeries tests")

    rng = np.random.default_rng(seed=42)
    n = 90
    dates = pd.date_range(start="2020-01-01", periods=n, freq="D")
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    x3 = rng.normal(size=n)
    y = 5 + 2.0 * x1 + rng.normal(0, 0.3, n)
    df = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3}, index=dates)

    model = cp.pymc_models.StateSpaceTimeSeries(
        level_order=1,
        seasonal_length=7,
        sample_kwargs={
            "chains": 1,
            "draws": 50,
            "tune": 50,
            "progressbar": False,
            "random_seed": 7,
        },
        vs_prior_type="spike_and_slab",
    )

    result = cp.InterruptedTimeSeries(
        data=df,
        treatment_time=dates[70],
        formula="y ~ 0 + x1 + x2 + x3",
        model=model,
    ).fit()

    assert "beta_exog" in result.idata.posterior
    assert "gamma_beta_exog" in result.idata.posterior

    incl = model.get_inclusion_probabilities()
    assert isinstance(incl, pd.DataFrame)
    assert list(incl.index) == ["x1", "x2", "x3"]
    assert ((incl["prob"] >= 0) & (incl["prob"] <= 1)).all()

    assert np.isfinite(result.result.impact_post.values).all()


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.correctness
# About 6 minutes on CI runners, so it runs in the nightly workflow rather than the PR correctness step.
@pytest.mark.nightly
def test_its_state_space_variable_selection_recovery(genuine_pymc_sampling):
    """Irrelevant covariates shrink out under the spike-and-slab prior.

    The genuine-sampling guard also applies when mocked structural tests run earlier in this module. Selection is asserted through the inclusion-probability ranking, not `beta_exog` point estimates, because the state-space `P0` lets the regression states drift from the parameter, which attenuates the point estimates without affecting the ranking.
    """
    try:
        from pymc_extras.statespace import structural  # noqa: F401
    except ImportError:
        pytest.skip("pymc-extras is required for StateSpaceTimeSeries tests")

    rng = np.random.default_rng(seed=157)
    n = 120
    dates = pd.date_range(start="2022-01-01", periods=n, freq="D")
    X = rng.normal(size=(n, 6))
    y = 3.0 + 2.0 * X[:, 0] - 1.5 * X[:, 1] + rng.normal(0, 0.3, size=n)
    df = pd.DataFrame({"y": y, **{f"x{i + 1}": X[:, i] for i in range(6)}}, index=dates)

    model = cp.pymc_models.StateSpaceTimeSeries(
        level_order=1,
        seasonal_length=7,
        sample_kwargs={
            "chains": 2,
            "draws": 400,
            "tune": 400,
            "cores": 1,
            "target_accept": 0.9,
            "progressbar": False,
            "random_seed": 157,
        },
        vs_prior_type="spike_and_slab",
    )
    cp.InterruptedTimeSeries(
        data=df,
        treatment_time=dates[100],
        formula="y ~ 0 + x1 + x2 + x3 + x4 + x5 + x6",
        model=model,
    ).fit()

    assert model.idata is not None
    assert "sample_stats" in model.idata

    # x1, x2 are in the DGP, x3-x6 are noise. The attenuation documented in
    # the class docstring pulls every inclusion probability toward the
    # Beta(2, 2) prior mean of 0.5, so the gates are ranking and separation,
    # not absolute levels.
    # Calibration (seed 157, 2 chains, 400 draws/tune, target_accept 0.9):
    # relevant probs ~0.42-0.45, irrelevant ~0.23-0.25, worst-pair gap
    # 0.163, mean gap 0.187; the limits below keep roughly 2-3x headroom.
    incl = model.get_inclusion_probabilities()
    relevant = incl["prob"][["x1", "x2"]]
    irrelevant = incl["prob"][["x3", "x4", "x5", "x6"]]
    assert relevant.min() > irrelevant.max()
    assert relevant.min() - irrelevant.max() >= 0.05
    assert relevant.mean() - irrelevant.mean() >= 0.10
