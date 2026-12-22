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
from typing import Literal

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
import pytest
import xarray as xr
from pymc_extras.prior import Prior

import causalpy as cp
from causalpy.custom_exceptions import GroupNotSampledException
from causalpy.experiments.model_adapter import PyMCModelAdapter
from causalpy.pymc_models import (
    ETWFERegression,
    LinearRegression,
    PyMCModel,
    SoftmaxWeightedSumFitter,
    SyntheticDifferenceInDifferencesWeightFitter,
    WeightedSumFitter,
    _extend_datatree_left,
    _softmax_simplex_weights,
)

sample_kwargs = {"tune": 20, "draws": 20, "chains": 2, "cores": 2}


class MyToyModel(PyMCModel):
    """
    A subclass of PyMCModel with a simple regression model for use in tests.
    """

    def build_model(self, X, y, coords):
        """
        Required .build_model() method of a PyMCModel subclass

        This is a basic 1-variable linear regression model for use in tests.
        """
        with self:
            # Ensure treated_units coordinate exists for consistency
            if "treated_units" not in coords:
                coords = coords.copy() if coords else {}
                coords["treated_units"] = ["unit_0"]

            self.add_coords(coords)
            X_ = pm.Data(name="X", value=X, dims=["obs_ind", "coeffs"])
            y_ = pm.Data(name="y", value=y, dims=["obs_ind", "treated_units"])
            beta = pm.Normal("beta", mu=0, sigma=1, dims=["treated_units", "coeffs"])
            sigma = pm.HalfNormal("y_hat_sigma", sigma=1, dims="treated_units")
            mu = pm.Deterministic(
                "mu", pm.math.dot(X_, beta.T), dims=["obs_ind", "treated_units"]
            )
            pm.Normal(
                "y_hat",
                mu=mu,
                sigma=sigma,
                observed=y_,
                dims=["obs_ind", "treated_units"],
            )


class TestPyMCModel:
    """
    Related tests that check aspects of PyMCModel objects.
    """

    def test_init(self):
        """
        Test initialization.

        Creates PyMCModel() object and checks that idata is None and no sample
        kwargs are specified.
        """
        mb = PyMCModel()
        assert mb.idata is None
        assert mb.sample_kwargs == {}

    @pytest.mark.parametrize(
        argnames="coords", argvalues=[{"a": 1}, None], ids=["coords-dict", "coord-None"]
    )
    @pytest.mark.parametrize(
        argnames="y", argvalues=[np.ones(3), None], ids=["y-array", "y-None"]
    )
    @pytest.mark.parametrize(
        argnames="X", argvalues=[np.ones(2), None], ids=["X-array", "X-None"]
    )
    def test_model_builder(self, X, y, coords) -> None:
        """
        Tests that a PyMCModel() object without a .build_model() method raises
        appropriate exception.
        """
        with pytest.raises(
            NotImplementedError, match="This method must be implemented by a subclass"
        ):
            PyMCModel().build_model(X=X, y=y, coords=coords)

    def test_fit_build_not_implemented(self):
        """
        Tests that a PyMCModel() object without a .fit() method raises appropriate
        exception.
        """
        with pytest.raises(
            NotImplementedError, match="This method must be implemented by a subclass"
        ):
            X = xr.DataArray(
                np.ones((2, 1)),
                dims=["obs_ind", "coeffs"],
                coords={"obs_ind": [0, 1], "coeffs": ["x"]},
            )
            y = xr.DataArray(
                np.ones((2, 1)),
                dims=["obs_ind", "treated_units"],
                coords={"obs_ind": [0, 1], "treated_units": ["unit_0"]},
            )
            PyMCModel().fit(X=X, y=y, coords={"a": 1})

    @pytest.mark.parametrize(
        ("X", "y", "match"),
        [
            (
                {"unit": xr.DataArray([1.0], dims=["obs_ind"])},
                xr.DataArray([1.0], dims=["obs_ind"]),
                "both be xarray.DataArray",
            ),
            (
                {"unit": np.array([1.0])},
                {"unit": xr.DataArray([1.0], dims=["obs_ind"])},
                "mapping strings to xarray.DataArray",
            ),
        ],
        ids=["mixed-direct-and-mapping", "mapping-with-non-dataarray-value"],
    )
    def test_fit_rejects_mixed_or_malformed_input_shapes(self, X, y, match) -> None:
        """Fit rejects non-DataArray pairs before model construction."""
        with pytest.raises(TypeError, match=match):
            MyToyModel().fit(X=X, y=y)

    def test_base_mapping_fit_rejects_unsupported_model(self) -> None:
        """The mapping fit capability fails clearly on ordinary PyMC models."""
        data = {"unit": xr.DataArray([1.0], dims=["obs_ind"])}
        with pytest.raises(TypeError, match="does not support mapping-valued inputs"):
            PyMCModelAdapter(MyToyModel()).fit(X=data, y=data)

    def test_adapter_rejects_mixed_mapping_and_array_inputs(self) -> None:
        """The adapter requires predictor and target containers to match."""
        data = xr.DataArray([1.0], dims=["obs_ind"])
        with pytest.raises(
            TypeError, match="either both be mappings or both be arrays"
        ):
            PyMCModelAdapter(MyToyModel()).fit(X={"unit": data}, y=data)

    @pytest.mark.parametrize(
        argnames="coords",
        argvalues=[None, {"a": 1}],
        ids=["None-coords", "dict-coords"],
    )
    def test_fit_predict(self, coords, rng, mock_pymc_sample) -> None:
        """
        Test fit and predict methods on MyToyModel.

        Generates normal data, fits the model, makes predictions, scores the model
        then:
        1. checks that model.idata is an xr.DataTree
        2. checks that beta, sigma, mu, and y_hat can be extract from idata
        3. checks score is a pandas series of the correct shape
        4. checks that predictions are xr.DataTree
        """
        X = rng.normal(loc=0, scale=1, size=(20, 2))
        y = rng.normal(loc=0, scale=1, size=(20, 1))  # Now 2D with single treated unit

        # Convert to xr.DataArrays with proper dimensions
        X = xr.DataArray(
            X,
            dims=["obs_ind", "coeffs"],
            coords={"obs_ind": np.arange(20), "coeffs": ["x1", "x2"]},
        )
        y = xr.DataArray(
            y,
            dims=["obs_ind", "treated_units"],
            coords={"obs_ind": np.arange(20), "treated_units": ["unit_0"]},
        )

        # Create base coords
        base_coords = {
            "obs_ind": np.arange(20),
            "coeffs": ["x1", "x2"],
            "treated_units": ["unit_0"],
        }

        # Only update with coords if it contains coordinate arrays, not arbitrary values
        if coords is not None:
            # Filter out non-coordinate values (e.g., {"a": 1} is not a coordinate)
            coord_keys = {"obs_ind", "coeffs", "treated_units"}
            for key, value in coords.items():
                if key in coord_keys:
                    base_coords[key] = value

        model = MyToyModel(sample_kwargs={"chains": 2, "draws": 2})
        model.fit(X, y, coords=base_coords)
        predictions = model.predict(X=X)
        score = model.score(X=X, y=y)
        assert isinstance(model.idata, xr.DataTree)
        assert "posterior" in model.idata
        assert "prior_predictive" in model.idata
        assert "posterior_predictive" in model.idata
        assert az.extract(data=model.idata, var_names=["beta"]).shape == (
            1,
            2,
            2 * 2,
        )  # (treated_units, coeffs, sample)
        assert az.extract(data=model.idata, var_names=["y_hat_sigma"]).shape == (
            1,
            2 * 2,
        )  # (treated_units, sample)
        assert az.extract(data=model.idata, var_names=["mu"]).shape == (
            20,
            1,
            2 * 2,
        )  # (obs_ind, treated_units, sample)
        assert az.extract(
            data=model.idata, group="posterior_predictive", var_names=["y_hat"]
        ).shape == (20, 1, 2 * 2)  # (obs_ind, treated_units, sample)
        assert isinstance(score, pd.Series)
        assert score.shape == (2,)  # Still 2 metrics (r2 and r2_std)
        # Test that the score follows the new unified format
        assert "unit_0_r2" in score.index
        assert "unit_0_r2_std" in score.index
        assert isinstance(predictions, xr.DataTree)

    def test_predict_preserves_datetime_obs_ind(self, rng, mock_pymc_sample):
        """Predict reattaches the caller's datetime coordinates to the DataTree."""
        dates = pd.date_range("2024-01-01", periods=8, freq="D")
        X = xr.DataArray(
            rng.normal(size=(len(dates), 1)),
            dims=["obs_ind", "coeffs"],
            coords={"obs_ind": dates, "coeffs": ["x"]},
        )
        y = xr.DataArray(
            rng.normal(size=(len(dates), 1)),
            dims=["obs_ind", "treated_units"],
            coords={"obs_ind": dates, "treated_units": ["unit_0"]},
        )
        model = MyToyModel(sample_kwargs={"chains": 1, "draws": 2})
        model.fit(
            X,
            y,
            coords={
                "obs_ind": np.arange(len(dates)),
                "coeffs": ["x"],
                "treated_units": ["unit_0"],
            },
        )

        prediction = model.predict(X)

        np.testing.assert_array_equal(
            prediction["posterior_predictive"].to_dataset().coords["obs_ind"].values,
            X.coords["obs_ind"].values,
        )


class NonStandardDataModel(PyMCModel):
    """Subclass using non-default data node names without overriding _data_setter."""

    def build_model(self, X, y, coords):
        with self:
            if "treated_units" not in coords:
                coords = coords.copy() if coords else {}
                coords["treated_units"] = ["unit_0"]
            self.add_coords(coords)
            X_ = pm.Data(name="X_design", value=X, dims=["obs_ind", "coeffs"])
            y_ = pm.Data(name="y_obs", value=y, dims=["obs_ind", "treated_units"])
            beta = pm.Normal("beta", mu=0, sigma=1, dims=["treated_units", "coeffs"])
            sigma = pm.HalfNormal("y_hat_sigma", sigma=1, dims="treated_units")
            mu = pm.Deterministic(
                "mu", pm.math.dot(X_, beta.T), dims=["obs_ind", "treated_units"]
            )
            pm.Normal(
                "y_hat",
                mu=mu,
                sigma=sigma,
                observed=y_,
                dims=["obs_ind", "treated_units"],
            )


class TestDataSetterValidation:
    """Tests for _data_setter validation of expected data nodes."""

    @pytest.fixture()
    def xy_and_coords(self, rng):
        X = xr.DataArray(
            rng.normal(size=(20, 2)),
            dims=["obs_ind", "coeffs"],
            coords={"obs_ind": np.arange(20), "coeffs": ["x1", "x2"]},
        )
        y = xr.DataArray(
            rng.normal(size=(20, 1)),
            dims=["obs_ind", "treated_units"],
            coords={"obs_ind": np.arange(20), "treated_units": ["unit_0"]},
        )
        coords = {
            "obs_ind": np.arange(20),
            "coeffs": ["x1", "x2"],
            "treated_units": ["unit_0"],
        }
        return X, y, coords

    def test_mismatched_X_raises(self, xy_and_coords, mock_pymc_sample):
        """Subclass with non-standard data node names gets a clear ValueError."""
        X, y, coords = xy_and_coords
        model = NonStandardDataModel(sample_kwargs={"chains": 2, "draws": 2})
        model.fit(X, y, coords=coords)
        with pytest.raises(ValueError, match="Data node 'X' not found"):
            model.predict(X=X)

    def test_missing_y_raises(self, xy_and_coords, mock_pymc_sample):
        """When only y is renamed, error message references 'y'."""

        class OnlyYRenamed(PyMCModel):
            def build_model(self, X, y, coords):
                with self:
                    coords = coords.copy() if coords else {}
                    coords.setdefault("treated_units", ["unit_0"])
                    self.add_coords(coords)
                    X_ = pm.Data("X", X, dims=["obs_ind", "coeffs"])
                    y_ = pm.Data("outcome", y, dims=["obs_ind", "treated_units"])
                    beta = pm.Normal(
                        "beta", mu=0, sigma=1, dims=["treated_units", "coeffs"]
                    )
                    sigma = pm.HalfNormal("y_hat_sigma", sigma=1, dims="treated_units")
                    mu = pm.Deterministic(
                        "mu",
                        pm.math.dot(X_, beta.T),
                        dims=["obs_ind", "treated_units"],
                    )
                    pm.Normal("y_hat", mu=mu, sigma=sigma, observed=y_)

        X, y, coords = xy_and_coords
        model = OnlyYRenamed(sample_kwargs={"chains": 2, "draws": 2})
        model.fit(X, y, coords=coords)
        with pytest.raises(ValueError, match="Data node 'y' not found"):
            model.predict(X=X)

    def test_standard_data_nodes_predict(self, rng, mock_pymc_sample):
        """Standard model with 'X' and 'y' data nodes exercises validation happy path."""
        from causalpy.pymc_models import LinearRegression

        X = xr.DataArray(
            rng.normal(size=(10, 1)),
            dims=["obs_ind", "coeffs"],
            coords={"obs_ind": np.arange(10), "coeffs": ["x1"]},
        )
        y = xr.DataArray(
            rng.normal(size=(10, 1)),
            dims=["obs_ind", "treated_units"],
            coords={"obs_ind": np.arange(10), "treated_units": ["unit_0"]},
        )
        coords = {
            "obs_ind": np.arange(10),
            "coeffs": ["x1"],
            "treated_units": ["unit_0"],
        }
        model = LinearRegression(sample_kwargs={"chains": 2, "draws": 2})
        model.fit(X, y, coords=coords)
        predictions = model.predict(X=X)
        assert isinstance(predictions, xr.DataTree)

    def test_standard_data_nodes_predict_without_coords(self, rng, mock_pymc_sample):
        """Prediction retains fitted unit width when no coordinate mapping is supplied."""
        X = xr.DataArray(
            rng.normal(size=(10, 1)),
            dims=["obs_ind", "coeffs"],
            coords={"obs_ind": np.arange(10), "coeffs": ["x1"]},
        )
        y = xr.DataArray(
            rng.normal(size=(10, 1)),
            dims=["obs_ind", "treated_units"],
            coords={"obs_ind": np.arange(10), "treated_units": ["unit_0"]},
        )
        model = LinearRegression(sample_kwargs={"chains": 2, "draws": 2})

        model.fit(X, y)
        np.testing.assert_array_equal(model.coords["obs_ind"], X.coords["obs_ind"])
        np.testing.assert_array_equal(model.coords["coeffs"], X.coords["coeffs"])
        np.testing.assert_array_equal(
            model.coords["treated_units"], y.coords["treated_units"]
        )
        predictions = model.predict(X=X)
        score = model.score(X=X, y=y)

        assert isinstance(predictions, xr.DataTree)
        assert predictions["posterior_predictive"]["mu"].sizes["treated_units"] == 1
        assert "unit_0_r2" in score


def test_idata_property(mock_pymc_sample, did_data):
    """Test that we can access the idata property of the model"""
    result = cp.DifferenceInDifferences(
        did_data,
        formula="y ~ 1 + group + t + group:post_treatment",
        time_variable_name="t",
        group_variable_name="group",
        model=cp.pymc_models.LinearRegression(sample_kwargs=sample_kwargs),
    ).fit(**sample_kwargs)
    assert hasattr(result, "idata")
    assert isinstance(result.idata, xr.DataTree)


def test_prior_merge_adds_groups_without_overwriting_sample_groups():
    """Post-sample prior merging preserves the sample tree's shared groups."""
    sample_idata = xr.DataTree.from_dict(
        {
            "posterior": xr.Dataset({"beta": xr.DataArray([1.0], dims="draw")}),
            "observed_data": xr.Dataset({"y_hat": xr.DataArray([2.0], dims="obs_ind")}),
            "constant_data": xr.Dataset({"X": xr.DataArray([3.0], dims="obs_ind")}),
        }
    )
    prior_idata = xr.DataTree.from_dict(
        {
            "prior": xr.Dataset({"beta": xr.DataArray([4.0], dims="draw")}),
            "prior_predictive": xr.Dataset(
                {"y_hat": xr.DataArray([5.0], dims="obs_ind")}
            ),
            "observed_data": xr.Dataset({"y_hat": xr.DataArray([6.0], dims="obs_ind")}),
            "constant_data": xr.Dataset({"X": xr.DataArray([7.0], dims="obs_ind")}),
        }
    )
    sample_observed = sample_idata["observed_data"].to_dataset().copy()
    sample_constant = sample_idata["constant_data"].to_dataset().copy()
    prior = prior_idata["prior"].to_dataset().copy()
    prior_predictive = prior_idata["prior_predictive"].to_dataset().copy()

    merged = _extend_datatree_left(sample_idata, prior_idata)

    assert merged is sample_idata
    assert {"posterior", "prior", "prior_predictive"} <= set(merged.children)
    xr.testing.assert_identical(merged["observed_data"].to_dataset(), sample_observed)
    xr.testing.assert_identical(merged["constant_data"].to_dataset(), sample_constant)
    xr.testing.assert_identical(merged["prior"].to_dataset(), prior)
    xr.testing.assert_identical(
        merged["prior_predictive"].to_dataset(), prior_predictive
    )


def test_propensity_score_fit_returns_datatree_groups(mock_pymc_sample):
    """Propensity fitting retains posterior, prior predictive, and PPC groups."""
    X = np.ones((8, 1))
    t = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    model = cp.pymc_models.PropensityScore(
        sample_kwargs={"chains": 1, "draws": 2, "progressbar": False}
    )

    idata = model.fit(
        X=X,
        t=t,
        coords={"obs_ind": np.arange(len(t)), "coeffs": ["intercept"]},
    )

    assert isinstance(idata, xr.DataTree)
    assert {"posterior", "prior_predictive", "posterior_predictive"} <= set(
        idata.children
    )


def test_propensity_fit_outcome_model_returns_datatree(mock_pymc_sample):
    """The outcome-model posterior update retains prior predictive groups."""
    X = np.ones((8, 1))
    t = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    model = cp.pymc_models.PropensityScore(
        sample_kwargs={"chains": 1, "draws": 2, "progressbar": False}
    )
    model.fit(
        X=X,
        t=t,
        coords={"obs_ind": np.arange(len(t)), "coeffs": ["intercept"]},
    )

    idata, _ = model.fit_outcome_model(
        X_outcome=pd.DataFrame({"intercept": np.ones(len(t))}),
        y=pd.Series(np.linspace(0.0, 1.0, len(t))),
        coords={"outcome_coeffs": ["intercept"]},
    )

    assert isinstance(idata, xr.DataTree)
    assert {"prior_predictive", "posterior"} <= set(idata.children)


seeds = [1234, 42, 123456789]


@pytest.mark.parametrize("seed", seeds)
def test_result_reproducibility(seed, mock_pymc_sample, did_data):
    """Test that we can reproduce the results from the model. We could in theory test
    this with all the model and experiment types, but what is being targeted is
    the PyMCModel.fit method, so we should be safe testing with just one model. Here
    we use the DifferenceInDifferences experiment class."""
    # Set a random seed
    sample_kwargs["random_seed"] = seed
    # Calculate the result twice
    result1 = cp.DifferenceInDifferences(
        did_data,
        formula="y ~ 1 + group + t + group:post_treatment",
        time_variable_name="t",
        group_variable_name="group",
        model=cp.pymc_models.LinearRegression(sample_kwargs=sample_kwargs),
    ).fit(**sample_kwargs)
    result2 = cp.DifferenceInDifferences(
        did_data,
        formula="y ~ 1 + group + t + group:post_treatment",
        time_variable_name="t",
        group_variable_name="group",
        model=cp.pymc_models.LinearRegression(sample_kwargs=sample_kwargs),
    ).fit(**sample_kwargs)
    assert np.all(result1.idata.posterior.mu == result2.idata.posterior.mu)
    assert np.all(result1.idata.prior.mu == result2.idata.prior.mu)
    assert np.all(
        result1.idata.prior_predictive.y_hat == result2.idata.prior_predictive.y_hat
    )


@pytest.fixture(scope="module")
def synthetic_control_data(rng):
    """Generate synthetic data with multiple treated and control units."""
    n_obs = 50  # Smaller for faster tests
    n_control = 4
    n_treated = 3

    # Control unit data
    control_data = {}
    for i in range(n_control):
        control_data[f"control_{i}"] = rng.normal(0, 1, n_obs)

    # Treated unit data (combinations of control units with some noise)
    treated_data = {}
    for j in range(n_treated):
        # Each treated unit is a different weighted combination of controls
        weights = rng.dirichlet(np.ones(n_control))
        treated_data[f"treated_{j}"] = sum(
            weights[i] * control_data[f"control_{i}"] for i in range(n_control)
        ) + rng.normal(0, 0.1, n_obs)

    # Create DataFrame
    df = pd.DataFrame({**control_data, **treated_data})

    # Prepare data for model
    control_units = [f"control_{i}" for i in range(n_control)]
    treated_units = [f"treated_{j}" for j in range(n_treated)]

    X = xr.DataArray(
        df[control_units].values,
        dims=["obs_ind", "coeffs"],
        coords={
            "obs_ind": df.index,
            "coeffs": control_units,
        },
    )

    y = xr.DataArray(
        df[treated_units].values,
        dims=["obs_ind", "treated_units"],
        coords={
            "obs_ind": df.index,
            "treated_units": treated_units,
        },
    )

    coords = {
        "coeffs": control_units,
        "treated_units": treated_units,
        "obs_ind": np.arange(n_obs),
    }

    return X, y, coords, control_units, treated_units


@pytest.fixture(scope="module")
def single_treated_data(rng):
    """Generate synthetic data with single treated unit for backward compatibility testing."""
    n_obs = 50
    n_control = 4

    # Control unit data
    control_data = {}
    for i in range(n_control):
        control_data[f"control_{i}"] = rng.normal(0, 1, n_obs)

    # Single treated unit data
    weights = rng.dirichlet(np.ones(n_control))
    treated_data = {
        "treated_0": sum(
            weights[i] * control_data[f"control_{i}"] for i in range(n_control)
        )
        + rng.normal(0, 0.1, n_obs)
    }

    # Create DataFrame
    df = pd.DataFrame({**control_data, **treated_data})

    # Prepare data for model
    control_units = [f"control_{i}" for i in range(n_control)]
    treated_units = ["treated_0"]

    X = xr.DataArray(
        df[control_units].values,
        dims=["obs_ind", "coeffs"],
        coords={
            "obs_ind": df.index,
            "coeffs": control_units,
        },
    )

    y = xr.DataArray(
        df[treated_units].values,
        dims=["obs_ind", "treated_units"],
        coords={
            "obs_ind": df.index,
            "treated_units": treated_units,
        },
    )

    coords = {
        "coeffs": control_units,
        "treated_units": treated_units,
        "obs_ind": np.arange(n_obs),
    }

    return X, y, coords, control_units, treated_units


class TestWeightedSumFitterMultiUnit:
    """Tests for WeightedSumFitter with multiple treated units."""

    def test_multi_unit_fitting(self, synthetic_control_data):
        """Test that WeightedSumFitter can fit with multiple treated units."""
        X, y, coords, control_units, treated_units = synthetic_control_data

        wsf = WeightedSumFitter(sample_kwargs=sample_kwargs)
        result = wsf.fit(X, y, coords=coords)

        # Check that fitting was successful
        assert isinstance(result, xr.DataTree)
        assert "posterior" in result
        assert "posterior_predictive" in result

    def test_multi_unit_predictions(self, synthetic_control_data):
        """Test that predictions work correctly with multiple treated units."""
        X, y, coords, control_units, treated_units = synthetic_control_data

        wsf = WeightedSumFitter(sample_kwargs=sample_kwargs)
        wsf.fit(X, y, coords=coords)

        # Test prediction
        pred = wsf.predict(X)

        # Check prediction structure
        assert isinstance(pred, xr.DataTree)
        assert "posterior_predictive" in pred

        # Check shapes - should be (chains, draws, obs_ind, treated_units)
        mu_shape = pred["posterior_predictive"]["mu"].shape
        y_hat_shape = pred["posterior_predictive"]["y_hat"].shape

        expected_shape = (
            sample_kwargs["chains"],
            sample_kwargs["draws"],
            len(X),
            len(treated_units),
        )
        assert mu_shape == expected_shape
        assert y_hat_shape == expected_shape

        # Check dimensions
        assert pred["posterior_predictive"]["mu"].dims == (
            "chain",
            "draw",
            "obs_ind",
            "treated_units",
        )
        assert pred["posterior_predictive"]["y_hat"].dims == (
            "chain",
            "draw",
            "obs_ind",
            "treated_units",
        )

    def test_multi_unit_coefficients(self, synthetic_control_data):
        """Test that coefficients are correctly structured for multiple treated units."""
        X, y, coords, control_units, treated_units = synthetic_control_data

        wsf = WeightedSumFitter(sample_kwargs=sample_kwargs)
        wsf.fit(X, y, coords=coords)

        # Extract coefficients
        beta = az.extract(wsf.idata.posterior, var_names="beta")
        sigma = az.extract(wsf.idata.posterior, var_names="y_hat_sigma")

        # Check beta dimensions: should be (sample, treated_units, coeffs)
        assert "treated_units" in beta.dims
        assert "coeffs" in beta.dims
        assert len(beta.coords["treated_units"]) == len(treated_units)
        assert len(beta.coords["coeffs"]) == len(control_units)

        # Check sigma dimensions: should be (sample, treated_units)
        assert "treated_units" in sigma.dims
        assert len(sigma.coords["treated_units"]) == len(treated_units)

        # Test that coefficients are positive (Dirichlet constraint)
        assert (beta > 0).all()

        # Test that coefficients sum to 1 for each treated unit (Dirichlet constraint)
        beta_sums = beta.sum(dim="coeffs")
        np.testing.assert_allclose(beta_sums, 1.0, rtol=1e-10)

    def test_backward_compatibility_single_unit(self, single_treated_data):
        """Test that single treated unit still works (backward compatibility)."""
        X, y, coords, control_units, treated_units = single_treated_data

        wsf = WeightedSumFitter(sample_kwargs=sample_kwargs)
        result = wsf.fit(X, y, coords=coords)

        # Check that fitting was successful
        assert isinstance(result, xr.DataTree)

        # Test prediction
        pred = wsf.predict(X)

        # Now always has treated_units dimension, even for single unit
        mu_shape = pred["posterior_predictive"]["mu"].shape
        expected_shape = (sample_kwargs["chains"], sample_kwargs["draws"], len(X), 1)
        assert mu_shape == expected_shape

    def test_adapter_print_coefficients_multi_unit(
        self, synthetic_control_data, capsys
    ):
        """The shared adapter formatter handles multiple treated units."""
        X, y, coords, control_units, treated_units = synthetic_control_data

        wsf = WeightedSumFitter(sample_kwargs=sample_kwargs)
        wsf.fit(X, y, coords=coords)

        # Test coefficient printing
        PyMCModelAdapter(wsf).print_coefficients(control_units, round_to=3)

        captured = capsys.readouterr()
        output = captured.out

        # Check that output contains information for each treated unit
        for unit in treated_units:
            assert f"Treated unit: {unit}" in output

        # Check that output contains each control unit name
        for control in control_units:
            assert control in output

        assert "y_hat_sigma" not in output

    def test_scoring_multi_unit(self, synthetic_control_data):
        """Test that scoring works with multiple treated units."""
        X, y, coords, control_units, treated_units = synthetic_control_data

        wsf = WeightedSumFitter(sample_kwargs=sample_kwargs)
        wsf.fit(X, y, coords=coords)

        # Test scoring
        score = wsf.score(X, y)

        # Score should be a pandas Series with separate r2 and r2_std for each treated unit
        assert isinstance(score, pd.Series)

        # Check that we have r2 and r2_std for each treated unit using unified format
        for i, _unit in enumerate(treated_units):
            assert f"unit_{i}_r2" in score.index
            assert f"unit_{i}_r2_std" in score.index

            # R2 should be reasonable (between 0 and 1 typically, though can be negative)
            assert score[f"unit_{i}_r2"] >= -1  # R2 can be negative for very bad fits
            assert (
                score[f"unit_{i}_r2_std"] >= 0
            )  # Standard deviation should be non-negative

    def test_scoring_single_unit(self, single_treated_data):
        """Test that scoring works with single treated unit (backward compatibility)."""
        X, y, coords, control_units, treated_units = single_treated_data

        wsf = WeightedSumFitter(sample_kwargs=sample_kwargs)
        wsf.fit(X, y, coords=coords)

        # Test scoring
        score = wsf.score(X, y)

        # Now consistently uses unified unit indexing even for single unit
        assert isinstance(score, pd.Series)
        assert "unit_0_r2" in score.index
        assert "unit_0_r2_std" in score.index

        # R2 should be reasonable
        assert score["unit_0_r2"] >= -1  # R2 can be negative for very bad fits
        assert score["unit_0_r2_std"] >= 0  # Standard deviation should be non-negative

    def test_r2_scores_differ_across_units(self, rng):
        """Test that R² scores are different for different treated units.

        This is a defensive test to ensure that each treated unit is being scored
        independently and not getting identical scores due to implementation bugs.
        """
        n_obs = 100  # Use more observations for better differentiation
        n_control = 4

        # Control unit data
        control_data = {}
        for i in range(n_control):
            control_data[f"control_{i}"] = rng.normal(0, 1, n_obs)

        # Create treated units with deliberately different quality of fit
        treated_data = {}

        # Treated unit 0: Good fit (close to control combination)
        weights_0 = rng.dirichlet(np.ones(n_control))
        treated_data["treated_0"] = sum(
            weights_0[i] * control_data[f"control_{i}"] for i in range(n_control)
        ) + rng.normal(0, 0.05, n_obs)  # Low noise

        # Treated unit 1: Medium fit
        weights_1 = rng.dirichlet(np.ones(n_control))
        treated_data["treated_1"] = sum(
            weights_1[i] * control_data[f"control_{i}"] for i in range(n_control)
        ) + rng.normal(0, 0.3, n_obs)  # Medium noise

        # Treated unit 2: Poor fit (mostly random)
        treated_data["treated_2"] = rng.normal(0, 2, n_obs)  # Largely independent

        # Create DataFrame
        df = pd.DataFrame({**control_data, **treated_data})

        # Prepare data for model
        control_units = [f"control_{i}" for i in range(n_control)]
        treated_units = ["treated_0", "treated_1", "treated_2"]

        X = xr.DataArray(
            df[control_units].values,
            dims=["obs_ind", "coeffs"],
            coords={
                "obs_ind": df.index,
                "coeffs": control_units,
            },
        )

        y = xr.DataArray(
            df[treated_units].values,
            dims=["obs_ind", "treated_units"],
            coords={
                "obs_ind": df.index,
                "treated_units": treated_units,
            },
        )

        coords = {
            "coeffs": control_units,
            "treated_units": treated_units,
            "obs_ind": np.arange(n_obs),
        }

        # Fit model and score
        wsf = WeightedSumFitter(sample_kwargs=sample_kwargs)
        wsf.fit(X, y, coords=coords)
        scores = wsf.score(X, y)

        # Extract R² values for each treated unit using unified format
        r2_values = [scores[f"unit_{i}_r2"] for i in range(len(treated_units))]

        # Test that not all R² values are the same
        # Use a tolerance to avoid issues with floating point precision
        assert not np.allclose(r2_values, r2_values[0], atol=1e-6), (
            f"All R² scores are too similar: {r2_values}. "
            "This suggests the scoring might not be working correctly for individual units."
        )

        # Test that the expected ordering holds (good > medium > poor fit)
        # Note: This might occasionally fail due to randomness, but should generally hold
        # We'll just check that they're not all identical and that we have reasonable variation
        r2_std = np.std(r2_values)
        assert r2_std > 0.01, (
            f"R² standard deviation is too low ({r2_std}), suggesting insufficient variation "
            "between treated units. This might indicate a scoring implementation issue."
        )


class TestSoftmaxSimplexWeights:
    """Tests for the _softmax_simplex_weights helper."""

    def test_produces_simplex_weights(self):
        """Test that helper produces a Deterministic variable on the simplex."""
        prior = Prior("Normal", mu=0, sigma=1.0, dims=["treated_units", "coeffs_raw"])
        with pm.Model() as model:
            model.add_coords(
                {
                    "coeffs": ["a", "b", "c"],
                    "coeffs_raw": ["b", "c"],
                    "treated_units": ["unit_0"],
                }
            )
            _softmax_simplex_weights(
                name="beta",
                prior=prior,
                n_rows=1,
                dims=["treated_units", "coeffs"],
            )
        assert "beta" in [v.name for v in model.deterministics]

    def test_pinned_first_logit(self):
        """Test that the first logit is pinned (3 coeffs -> 2 raw params)."""
        prior = Prior("Normal", mu=0, sigma=1.0, dims=["treated_units", "coeffs_raw"])
        with pm.Model() as model:
            model.add_coords(
                {
                    "coeffs": ["a", "b", "c"],
                    "coeffs_raw": ["b", "c"],
                    "treated_units": ["unit_0"],
                }
            )
            _softmax_simplex_weights(
                name="beta",
                prior=prior,
                n_rows=1,
                dims=["treated_units", "coeffs"],
            )
        # Should have beta_raw with 2 free parameters (not 3)
        raw_vars = [v for v in model.free_RVs if v.name == "beta_raw"]
        assert len(raw_vars) == 1
        # beta_raw should have shape (1, 2) — N-1 logits, not N
        assert raw_vars[0].eval().shape == (1, 2)

    def test_1d_branch(self):
        """Test the 1D path when prior has no treated_units dim."""
        prior = Prior("Normal", mu=0, sigma=1.0, dims=["coeffs_raw"])
        with pm.Model() as model:
            model.add_coords({"coeffs": ["a", "b", "c"], "coeffs_raw": ["b", "c"]})
            result = _softmax_simplex_weights(
                name="omega",
                prior=prior,
                n_rows=1,
                dims=["coeffs"],
            )
        # 1D prior should produce a 1D simplex of shape (3,)
        assert result.eval().shape == (3,)
        np.testing.assert_allclose(result.eval().sum(), 1.0)

    def test_rejects_non_normal_prior(self):
        """Test that a non-Normal prior raises ValueError."""
        prior = Prior("Dirichlet", a=[1, 1, 1], dims=["coeffs"])
        with pm.Model():  # noqa: SIM117
            with pytest.raises(ValueError, match="expects a Normal prior"):
                _softmax_simplex_weights(
                    name="beta",
                    prior=prior,
                    n_rows=1,
                    dims=["coeffs"],
                )


class TestSyntheticDifferenceInDifferencesWeightFitter:
    """Tests for the SDiD weight fitter model."""

    @pytest.fixture
    def sdid_data(self, rng):
        """Generate SDiD-shaped test data."""
        n_co = 5
        T_pre = 20

        Y_co_pre = rng.normal(0, 1, (T_pre, n_co))
        Y_tr_pre = rng.normal(0, 1, (T_pre, 1))
        Y_co_post = rng.normal(0, 1, (10, n_co))

        control_units = [f"c_{i}" for i in range(n_co)]

        y_unit = xr.DataArray(
            Y_tr_pre.mean(axis=1),
            dims=["obs_ind"],
            coords={"obs_ind": np.arange(T_pre)},
        )
        y_time = xr.DataArray(
            Y_co_post.mean(axis=0),
            dims=["coeffs"],
            coords={"coeffs": control_units},
        )
        X_unit = xr.DataArray(
            Y_co_pre,
            dims=["obs_ind", "coeffs"],
            coords={"obs_ind": np.arange(T_pre), "coeffs": control_units},
        )
        X_time = xr.DataArray(
            Y_co_pre.T,
            dims=["coeffs", "obs_ind"],
            coords={"coeffs": control_units, "obs_ind": np.arange(T_pre)},
        )

        X = {"unit": X_unit, "time": X_time}
        y = {"unit": y_unit, "time": y_time}
        coords = {
            "coeffs": control_units,
            "obs_ind": np.arange(T_pre),
            "coeffs_raw": control_units[1:],
            "obs_ind_raw": list(range(1, T_pre)),
        }
        return X, y, coords

    def test_fitting_through_adapter_preserves_coordinate_labels(self, sdid_data):
        """Fitting through the adapter preserves the specialized mapping labels."""
        X, y, coords = sdid_data
        adapter = PyMCModelAdapter(
            SyntheticDifferenceInDifferencesWeightFitter(sample_kwargs=sample_kwargs)
        )
        result = adapter.fit(X, y, coords=coords)

        assert isinstance(result, xr.DataTree)
        assert "posterior" in result
        assert "omega" in result.posterior
        assert "lam" in result.posterior
        np.testing.assert_array_equal(
            result.posterior["omega"].coords["coeffs"].values,
            coords["coeffs"],
        )
        np.testing.assert_array_equal(
            result.posterior["lam"].coords["obs_ind"].values,
            coords["obs_ind"],
        )

    def test_mapping_fit_rejects_malformed_values(self, sdid_data):
        """The SDID mapping boundary rejects values without xarray labels."""
        X, y, coords = sdid_data
        X = {**X, "unit": np.asarray(X["unit"])}
        adapter = PyMCModelAdapter(SyntheticDifferenceInDifferencesWeightFitter())

        with pytest.raises(TypeError, match="mapping strings to xarray.DataArray"):
            adapter.fit(X, y, coords=coords)

    def test_direct_fit_rejects_mixed_mapping_and_array_inputs(self, sdid_data):
        """The direct SDID fit boundary requires matching input containers."""
        X, y, coords = sdid_data
        with pytest.raises(
            TypeError, match="either both be mappings or both be arrays"
        ):
            SyntheticDifferenceInDifferencesWeightFitter().fit(
                X,
                y["unit"],
                coords=coords,
            )

    def test_omega_is_simplex(self, sdid_data):
        """Test that omega weights sum to 1."""
        X, y, coords = sdid_data
        model = SyntheticDifferenceInDifferencesWeightFitter(
            sample_kwargs=sample_kwargs
        )
        model.fit(X, y, coords=coords)

        omega = model.idata.posterior["omega"]
        omega_sum = omega.sum(dim="coeffs")
        np.testing.assert_allclose(omega_sum.values, 1.0, atol=1e-5)

    def test_lam_is_simplex(self, sdid_data):
        """Test that lam (time) weights sum to 1."""
        X, y, coords = sdid_data
        model = SyntheticDifferenceInDifferencesWeightFitter(
            sample_kwargs=sample_kwargs
        )
        model.fit(X, y, coords=coords)

        lam = model.idata.posterior["lam"]
        lam_sum = lam.sum(dim="obs_ind")
        np.testing.assert_allclose(lam_sum.values, 1.0, atol=1e-5)


class TestSoftmaxWeightedSumFitterMultiUnit:
    """Tests for SoftmaxWeightedSumFitter with multiple treated units."""

    def test_multi_unit_fitting(self, synthetic_control_data):
        """Test that SoftmaxWeightedSumFitter can fit with multiple treated units."""
        X, y, coords, control_units, treated_units = synthetic_control_data

        wsf = SoftmaxWeightedSumFitter(sample_kwargs=sample_kwargs)
        result = wsf.fit(X, y, coords=coords)

        assert isinstance(result, xr.DataTree)
        assert "posterior" in result
        assert "posterior_predictive" in result

    def test_multi_unit_predictions(self, synthetic_control_data):
        """Test that predictions work correctly with multiple treated units."""
        X, y, coords, control_units, treated_units = synthetic_control_data

        wsf = SoftmaxWeightedSumFitter(sample_kwargs=sample_kwargs)
        wsf.fit(X, y, coords=coords)

        pred = wsf.predict(X)
        assert isinstance(pred, xr.DataTree)
        assert "posterior_predictive" in pred

    def test_coefficients_structure(self, synthetic_control_data):
        """Test that beta weights sum to 1 along coeffs dim (simplex constraint)."""
        X, y, coords, control_units, treated_units = synthetic_control_data

        wsf = SoftmaxWeightedSumFitter(sample_kwargs=sample_kwargs)
        wsf.fit(X, y, coords=coords)

        beta = wsf.idata.posterior["beta"]
        # Weights should sum to 1 along the coeffs dimension
        beta_sum = beta.sum(dim="coeffs")
        np.testing.assert_allclose(beta_sum.values, 1.0, atol=1e-5)

    def test_single_treated_backward_compat(self, single_treated_data):
        """Test that single treated unit still works."""
        X, y, coords, control_units, treated_units = single_treated_data

        wsf = SoftmaxWeightedSumFitter(sample_kwargs=sample_kwargs)
        result = wsf.fit(X, y, coords=coords)

        assert isinstance(result, xr.DataTree)
        assert "posterior" in result
        assert "beta" in result.posterior

    def test_scoring(self, synthetic_control_data):
        """Test that scoring works with multiple treated units."""
        X, y, coords, control_units, treated_units = synthetic_control_data

        wsf = SoftmaxWeightedSumFitter(sample_kwargs=sample_kwargs)
        wsf.fit(X, y, coords=coords)

        scores = wsf.score(X, y)
        assert isinstance(scores, pd.Series)
        for i, _unit in enumerate(treated_units):
            assert f"unit_{i}_r2" in scores.index

    def test_fit_infers_coords_from_labeled_arrays(self, synthetic_control_data):
        """Fit infers model coordinates from labeled DataArray inputs."""
        X, y, _coords, control_units, treated_units = synthetic_control_data
        wsf = SoftmaxWeightedSumFitter(sample_kwargs=sample_kwargs)
        result = wsf.fit(X, y)

        np.testing.assert_array_equal(
            result.posterior.coords["coeffs"].values,
            control_units,
        )
        np.testing.assert_array_equal(
            result.posterior.coords["treated_units"].values,
            treated_units,
        )
        np.testing.assert_array_equal(
            result.posterior.coords["obs_ind"].values,
            X.coords["obs_ind"].values,
        )


@pytest.fixture(scope="module")
def prior_test_data():
    """Generate test data for Prior integration tests (shared across all tests)."""
    rng = np.random.default_rng(42)
    X = xr.DataArray(
        rng.normal(loc=0, scale=1, size=(20, 2)),
        dims=["obs_ind", "coeffs"],
        coords={"obs_ind": np.arange(20), "coeffs": ["x1", "x2"]},
    )
    y = xr.DataArray(
        rng.normal(loc=0, scale=1, size=(20, 1)),
        dims=["obs_ind", "treated_units"],
        coords={"obs_ind": np.arange(20), "treated_units": ["unit_0"]},
    )
    coords = {
        "obs_ind": np.arange(20),
        "coeffs": ["x1", "x2"],
        "treated_units": ["unit_0"],
    }
    return X, y, coords


class TestPriorIntegration:
    """
    Test suite for Prior class integration with PyMC models.
    Tests the precedence system, data-driven priors, and Prior class usage.
    """

    def test_default_priors_property(self):
        """Test that default_priors property returns correct Prior objects."""
        model = LinearRegression()
        defaults = model.default_priors

        # Check that defaults is a dictionary with expected keys
        assert isinstance(defaults, dict)
        assert "beta" in defaults
        assert "y_hat" in defaults

        # Check that values are Prior objects
        assert isinstance(defaults["beta"], Prior)
        assert isinstance(defaults["y_hat"], Prior)

        # Check Prior configuration using correct API
        beta_prior = defaults["beta"]
        assert beta_prior.distribution == "Normal"
        assert beta_prior.parameters["mu"] == 0
        assert beta_prior.parameters["sigma"] == 50

    def test_priors_from_data_base_implementation(self, prior_test_data):
        """Test that base PyMCModel.priors_from_data returns empty dict."""
        X, y, coords = prior_test_data
        model = PyMCModel()
        data_priors = model.priors_from_data(X, y)
        assert isinstance(data_priors, dict)
        assert len(data_priors) == 0

    def test_weighted_sum_fitter_priors_from_data(self, prior_test_data):
        """Test WeightedSumFitter data-driven Dirichlet prior generation."""
        X, y, coords = prior_test_data
        model = WeightedSumFitter()
        data_priors = model.priors_from_data(X, y)

        # Should return beta prior based on X shape
        assert "beta" in data_priors
        beta_prior = data_priors["beta"]

        # Check it's a Dirichlet prior using correct API
        assert isinstance(beta_prior, Prior)
        assert beta_prior.distribution == "Dirichlet"

        # Check shape matches number of predictors
        assert len(beta_prior.parameters["a"]) == X.shape[1]  # 2 predictors
        assert np.allclose(beta_prior.parameters["a"], np.ones(2))

    def test_softmax_weighted_sum_fitter_priors_from_data(self, prior_test_data):
        """Test SoftmaxWeightedSumFitter data-driven Normal logit prior generation."""
        X, y, coords = prior_test_data
        model = SoftmaxWeightedSumFitter()
        data_priors = model.priors_from_data(X, y)

        # Should return beta_raw prior based on X shape minus 1 (pinned reference)
        assert "beta_raw" in data_priors
        beta_raw_prior = data_priors["beta_raw"]

        # Check it's a Normal prior
        assert isinstance(beta_raw_prior, Prior)
        assert beta_raw_prior.distribution == "Normal"

        # Check parameters
        assert beta_raw_prior.parameters["sigma"] == 1.0
        assert beta_raw_prior.parameters["mu"] == 0
        assert beta_raw_prior.dims == ("treated_units", "coeffs_raw")

    def test_sdid_weight_fitter_priors_from_data(self, prior_test_data):
        """Test SyntheticDifferenceInDifferencesWeightFitter prior generation."""
        X, y, coords = prior_test_data
        model = SyntheticDifferenceInDifferencesWeightFitter()
        X_dict = {"unit": X, "time": X}
        y_dict = {"unit": y, "time": y}
        data_priors = model.priors_from_data(X_dict, y_dict)

        assert "omega_raw" in data_priors
        assert "lam_raw" in data_priors
        assert data_priors["omega_raw"].distribution == "Normal"
        assert data_priors["lam_raw"].distribution == "Normal"
        assert data_priors["omega_raw"].parameters["sigma"] == 1.0
        assert data_priors["lam_raw"].parameters["sigma"] == 100.0

    def test_prior_precedence_system(self, prior_test_data):
        """Test that user priors override data-driven priors override defaults."""
        X, y, coords = prior_test_data
        # Create custom user prior
        user_beta_prior = Prior(
            "Normal", mu=100, sigma=10, dims=("treated_units", "coeffs")
        )

        model = LinearRegression(priors={"beta": user_beta_prior})

        # Before fit, should have user prior + defaults
        assert model.priors["beta"] == user_beta_prior
        assert "y_hat" in model.priors  # From defaults

        # After calling priors_from_data, user prior should remain
        data_priors = model.priors_from_data(X, y)
        merged_priors = {**data_priors, **model.priors}

        # User prior should override any data-driven prior
        assert merged_priors["beta"] == user_beta_prior

    def test_prior_precedence_integration_in_fit(self, prior_test_data):
        """Test the complete prior precedence system during fit()."""
        X, y, coords = prior_test_data
        # Create model with custom user prior
        custom_prior = Prior("Normal", mu=5, sigma=2, dims=("treated_units", "coeffs"))
        model = LinearRegression(
            priors={"beta": custom_prior},
            sample_kwargs={"tune": 5, "draws": 5, "chains": 1, "progressbar": False},
        )

        # Fit the model
        model.fit(X, y, coords=coords)

        # Check that the model was built with the custom prior
        # We can verify this by checking the model context
        assert model.idata is not None
        assert "beta" in model.idata.posterior

    def test_prior_dimensions_consistency(self):
        """Test that Prior dimensions are consistent with model expectations."""
        model = LinearRegression()

        # Check default priors have correct dimensions (tuples, not lists)
        beta_prior = model.default_priors["beta"]
        assert beta_prior.dims == ("treated_units", "coeffs")

        y_hat_prior = model.default_priors["y_hat"]
        assert y_hat_prior.dims == ("obs_ind", "treated_units")

        # Check that sigma component has correct dims
        sigma_prior = y_hat_prior.parameters["sigma"]
        assert isinstance(sigma_prior, Prior)
        assert sigma_prior.dims == ("treated_units",)

    def test_custom_prior_with_build_model(self, prior_test_data):
        """Test that custom priors work correctly in build_model."""
        # Create a custom Prior with different parameters
        custom_beta = Prior(
            "Normal",
            mu=0,
            sigma=10,  # Different from default (50)
            dims=("treated_units", "coeffs"),
        )
        custom_sigma = Prior(
            "HalfNormal",
            sigma=2,  # Different from default (1)
            dims=("treated_units",),
        )
        custom_y_hat = Prior(
            "Normal", sigma=custom_sigma, dims=("obs_ind", "treated_units")
        )

        model = LinearRegression(priors={"beta": custom_beta, "y_hat": custom_y_hat})

        # Build the model to ensure priors work
        X, y, coords = prior_test_data
        model.build_model(X, y, coords)

        # Check that variables were created in the model context
        with model:
            assert "beta" in model.named_vars
            assert "y_hat" in model.named_vars

    def test_prior_create_variable_integration(self, prior_test_data):
        """Test that Prior.create_variable works in model context."""
        X, y, coords = prior_test_data
        model = LinearRegression()
        model.build_model(X, y, coords)

        # Verify that Prior.create_variable was called successfully
        # by checking the created variables exist and have expected names
        with model:
            beta_var = model.named_vars["beta"]
            # Check that the variable exists and is a PyMC variable
            assert beta_var is not None
            assert hasattr(beta_var, "name")
            assert beta_var.name == "beta"

    def test_weighted_sum_fitter_dirichlet_prior_shape(self, prior_test_data):
        """Test that WeightedSumFitter creates correct Dirichlet shape."""
        _, y, _ = prior_test_data
        rng = np.random.default_rng(42)
        # Test with different numbers of control units
        for n_controls in [3, 5, 10]:
            X = xr.DataArray(
                rng.normal(size=(20, n_controls)),
                dims=["obs_ind", "coeffs"],
                coords={
                    "obs_ind": np.arange(20),
                    "coeffs": [f"control_{i}" for i in range(n_controls)],
                },
            )

            model = WeightedSumFitter()
            data_priors = model.priors_from_data(X, y)

            beta_prior = data_priors["beta"]
            assert len(beta_prior.parameters["a"]) == n_controls
            assert np.allclose(beta_prior.parameters["a"], np.ones(n_controls))

    def test_prior_none_handling(self):
        """Test that models handle None priors parameter correctly."""
        model = LinearRegression(priors=None)

        # Should still have default priors
        assert len(model.priors) > 0
        assert "beta" in model.priors
        assert "y_hat" in model.priors

    def test_empty_priors_dict(self):
        """Test that models handle empty priors dict correctly."""
        model = LinearRegression(priors={})

        # Should still have default priors
        assert len(model.priors) > 0
        assert "beta" in model.priors
        assert "y_hat" in model.priors

    def test_priors_from_data_called_during_fit(self, prior_test_data):
        """Test that priors_from_data is called and integrated during fit."""

        # Create a mock model that tracks priors_from_data calls
        class TrackingWeightedSumFitter(WeightedSumFitter):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.priors_from_data_called = False
                self.priors_from_data_args = None

            def priors_from_data(self, X, y):
                self.priors_from_data_called = True
                self.priors_from_data_args = (X, y)
                return super().priors_from_data(X, y)

        model = TrackingWeightedSumFitter(
            sample_kwargs={"tune": 2, "draws": 2, "chains": 1, "progressbar": False}
        )

        # Fit the model
        X, y, coords = prior_test_data
        model.fit(X, y, coords=coords)

        # Verify priors_from_data was called with correct arguments
        assert model.priors_from_data_called
        assert model.priors_from_data_args is not None

        # Verify the model has the Dirichlet prior after fitting
        assert "beta" in model.priors
        beta_prior = model.priors["beta"]
        assert beta_prior.distribution == "Dirichlet"


# ---------------------------------------------------------------------------
# ETWFERegression
# ---------------------------------------------------------------------------

# A small hand-checkable panel:
#   4 units x 5 periods, units 0 and 1 adopt at t=2, unit 2 adopts at t=3,
#   unit 3 is never treated. Event-time grid is [0, 1, 2].
ETWFE_N_UNITS = 4
ETWFE_N_PERIODS = 5
ETWFE_COHORTS = [2, 3]
ETWFE_EV_GRID = [0, 1, 2]
ETWFE_NEVER = 10**6


def etwfe_panel(n_covariates: int = 0, seed: int = 0) -> dict:
    """Build the index bundle for a small, hand-checkable staggered panel.

    Mirrors the array contract that ``_build_etwfe_index`` produces, but is built
    here with plain numpy so these tests do not depend on the experiment module.
    """
    n_units, n_periods = ETWFE_N_UNITS, ETWFE_N_PERIODS
    n_obs = n_units * n_periods
    unit_idx = np.repeat(np.arange(n_units), n_periods)
    time_idx = np.tile(np.arange(n_periods), n_units)

    adoption = np.array([2, 2, 3, ETWFE_NEVER])[unit_idx]
    treated = (adoption < ETWFE_NEVER) & (time_idx >= adoption)
    cohort_positions = {2: 0, 3: 1}
    cohort_idx = np.array([cohort_positions.get(int(g), 0) for g in adoption])
    ev_idx = np.where(treated, np.clip(time_idx - adoption, 0, 2), 0)
    effect_indicator = treated.astype(float)

    att_weights = np.zeros((len(ETWFE_COHORTS), len(ETWFE_EV_GRID)))
    for c, e in zip(cohort_idx[treated], ev_idx[treated], strict=True):
        att_weights[c, e] += 1.0
    att_weights /= att_weights.sum()

    dbar_unit = np.array(
        [effect_indicator[unit_idx == u].mean() for u in range(n_units)]
    )[unit_idx]
    dbar_unit = dbar_unit - dbar_unit.mean()
    dbar_time = np.array(
        [effect_indicator[time_idx == t].mean() for t in range(n_periods)]
    )[time_idx]
    dbar_time = dbar_time - dbar_time.mean()

    rng = np.random.default_rng(seed)
    y = xr.DataArray(
        rng.normal(size=(n_obs, 1)),
        dims=["obs_ind", "treated_units"],
        coords={"obs_ind": np.arange(n_obs), "treated_units": ["unit_0"]},
    )
    covariate_names = [f"x{i + 1}" for i in range(n_covariates)]
    X = xr.DataArray(
        rng.normal(size=(n_obs, n_covariates)),
        dims=["obs_ind", "coeffs"],
        coords={"obs_ind": np.arange(n_obs), "coeffs": covariate_names},
    )
    coords = {
        "obs_ind": np.arange(n_obs),
        "treated_units": ["unit_0"],
        "coeffs": covariate_names,
        "units": np.arange(n_units),
        "periods": np.arange(n_periods),
        "cohorts": ETWFE_COHORTS,
        "ev": ETWFE_EV_GRID,
    }

    return {
        "X": X,
        "y": y,
        "coords": coords,
        "covariate_names": covariate_names,
        "unit_idx": unit_idx,
        "time_idx": time_idx,
        "cohort_idx": cohort_idx,
        "ev_idx": ev_idx,
        "effect_indicator": effect_indicator,
        "att_weights": att_weights,
        "dbar_unit": dbar_unit,
        "dbar_time": dbar_time,
    }


def etwfe_inputs(
    panel: dict, conditioning: Literal["dummy", "mundlak"], **overrides
) -> tuple[dict, dict, dict]:
    """Pack a panel into the ``(X, y, coords)`` mapping inputs ETWFE builds from.

    ``overrides`` replace individual arrays; an override of ``None`` drops the key.
    """
    arrays = {
        key: panel[key]
        for key in ("unit_idx", "time_idx", "cohort_idx", "ev_idx", "effect_indicator")
    }
    if conditioning == "mundlak":
        arrays["dbar_unit"] = panel["dbar_unit"]
        arrays["dbar_time"] = panel["dbar_time"]
    att_weights = overrides.pop("att_weights", panel["att_weights"])
    arrays.update(overrides)
    X = {
        "X": panel["X"],
        **{
            name: xr.DataArray(np.asarray(values), dims="obs_ind")
            for name, values in arrays.items()
            if values is not None
        },
        "att_weights": xr.DataArray(
            np.asarray(att_weights, dtype=float), dims=["cohorts", "ev"]
        ),
    }
    return X, {"y": panel["y"]}, panel["coords"]


def fit_etwfe(
    panel: dict,
    conditioning: Literal["dummy", "mundlak"],
    **model_kwargs,
) -> ETWFERegression:
    """Fit an ``ETWFERegression`` on a panel produced by :func:`etwfe_panel`."""
    model = ETWFERegression(
        sample_kwargs={"chains": 2, "draws": 10, "progressbar": False}, **model_kwargs
    )
    model.fit(*etwfe_inputs(panel, conditioning))
    return model


def test_etwfe_regression_builds_dummy_variant(mock_pymc_sample):
    """The dummy variant creates free unit intercepts and no Mundlak terms."""
    panel = etwfe_panel()
    model = fit_etwfe(panel, "dummy")
    posterior = model.idata["posterior"].to_dataset()

    for name in ("alpha", "beta_t", "tau_bar", "sd_dev", "dev", "tau", "att"):
        assert name in posterior, f"{name} missing from posterior"

    assert posterior["alpha"].dims == ("chain", "draw", "units")
    assert posterior["beta_t"].dims == ("chain", "draw", "periods")
    assert posterior["tau_bar"].dims == ("chain", "draw", "ev")
    assert posterior["dev"].dims == ("chain", "draw", "cohorts", "ev")
    assert posterior["tau"].dims == ("chain", "draw", "cohorts", "ev")
    assert posterior["att"].dims == ("chain", "draw")

    # alpha is a free random variable under "dummy", not a Deterministic
    deterministic_names = {var.name for var in model.deterministics}
    assert "alpha" not in deterministic_names
    assert {"tau", "att", "mu"} <= deterministic_names

    # Mundlak-only machinery must be absent
    for name in ("g_u", "g_t", "mu_a", "sd_a", "a_z", "sd_bt"):
        assert name not in posterior
    assert "dbar_unit" not in model.named_vars
    assert "dbar_time" not in model.named_vars

    # No covariates were supplied
    assert "beta" not in posterior
    assert "X" not in model.named_vars


def test_etwfe_regression_builds_mundlak_variant(mock_pymc_sample):
    """The mundlak variant adds hierarchical intercepts and treatment means."""
    panel = etwfe_panel()
    model = fit_etwfe(panel, "mundlak")
    posterior = model.idata["posterior"].to_dataset()

    for name in (
        "alpha",
        "beta_t",
        "mu_a",
        "sd_a",
        "a_z",
        "sd_bt",
        "g_u",
        "g_t",
        "tau_bar",
        "sd_dev",
        "dev",
        "tau",
        "att",
    ):
        assert name in posterior, f"{name} missing from posterior"

    assert posterior["alpha"].dims == ("chain", "draw", "units")
    assert posterior["a_z"].dims == ("chain", "draw", "units")
    assert posterior["beta_t"].dims == ("chain", "draw", "periods")
    assert posterior["mu_a"].dims == ("chain", "draw")
    assert posterior["g_u"].dims == ("chain", "draw")
    assert posterior["g_t"].dims == ("chain", "draw")

    # alpha is a Deterministic under "mundlak" (non-centred parameterisation)
    deterministic_names = {var.name for var in model.deterministics}
    assert "alpha" in deterministic_names

    assert "dbar_unit" in model.named_vars
    assert "dbar_time" in model.named_vars


def test_etwfe_regression_fit_samples_both_phases(mock_pymc_sample):
    """fit() fills the prior groups and puts mu next to y_hat in the predictive."""
    panel = etwfe_panel()
    model = fit_etwfe(panel, "mundlak")

    for group in ("prior", "prior_predictive", "posterior", "posterior_predictive"):
        assert group in model.idata.children
    posterior_predictive = model.idata["posterior_predictive"]
    assert "y_hat" in posterior_predictive
    assert "mu" in posterior_predictive
    assert posterior_predictive["mu"].dims == (
        "chain",
        "draw",
        "obs_ind",
        "treated_units",
    )
    # The in-model estimand is a deterministic, so the prior phase carries it too
    assert "att" in model.idata["prior"]


def test_etwfe_regression_with_covariates(mock_pymc_sample):
    """Supplying covariates creates a beta with (treated_units, coeffs) dims."""
    panel = etwfe_panel(n_covariates=2)
    model = fit_etwfe(panel, "dummy")
    posterior = model.idata["posterior"]

    assert "beta" in posterior
    assert posterior["beta"].dims == ("chain", "draw", "treated_units", "coeffs")
    assert list(posterior["beta"].coords["coeffs"].values) == panel["covariate_names"]
    assert "X" in model.named_vars


def test_etwfe_regression_without_covariates_has_no_beta():
    """A zero-column X must not create an X data node or a beta variable."""
    panel = etwfe_panel(n_covariates=0)
    model = ETWFERegression()
    model.build_mapping(*etwfe_inputs(panel, "mundlak"))

    assert "beta" not in model.named_vars
    assert "X" not in model.named_vars


def test_etwfe_regression_clone_is_unfitted(mock_pymc_sample):
    """_clone() must return an unfitted instance of the same type."""
    panel = etwfe_panel()
    model = fit_etwfe(panel, "dummy")
    assert model.idata is not None

    clone = model._clone()
    assert type(clone) is ETWFERegression
    assert clone.idata is None
    assert not clone._built
    assert clone.sample_kwargs == model.sample_kwargs


def test_etwfe_regression_clone_preserves_user_priors():
    """User-supplied priors survive a clone, which PriorSensitivity relies on."""
    custom = Prior("Normal", mu=0, sigma=7, dims="ev")
    model = ETWFERegression(priors={"tau_bar": custom})
    clone = model._clone()
    assert clone.priors["tau_bar"] == custom


def test_etwfe_regression_data_setter_raises():
    """_data_setter is not supported: every index array is bound to the panel."""
    model = ETWFERegression()
    with pytest.raises(NotImplementedError, match="bound to the panel"):
        model._data_setter(np.ones((3, 2)))


def test_etwfe_regression_predict_raises_when_unsampled():
    """predict() names the missing lifecycle call before any draws exist."""
    model = ETWFERegression()
    with pytest.raises(GroupNotSampledException, match="Call fit"):
        model.predict()


def test_etwfe_regression_predict_returns_in_sample_mu(mock_pymc_sample):
    """predict() returns the group's in-sample mu draws in posterior_predictive."""
    panel = etwfe_panel()
    model = fit_etwfe(panel, "dummy")

    prediction = model.predict()
    assert isinstance(prediction, xr.DataTree)
    assert list(prediction.children) == ["posterior_predictive"]
    xr.testing.assert_allclose(
        prediction["posterior_predictive"]["mu"],
        model.idata["posterior"]["mu"],
    )
    prior_prediction = model.predict(group="prior")
    xr.testing.assert_allclose(
        prior_prediction["posterior_predictive"]["mu"],
        model.idata["prior"]["mu"],
    )

    # mu carries dims (chain, draw, obs_ind, treated_units), so score() and the
    # downstream impact machinery keep working off this in-sample prediction.
    scores = model.score(panel["X"], panel["y"])
    assert isinstance(scores, pd.Series)
    assert prediction["posterior_predictive"]["mu"].dims[-2:] == (
        "obs_ind",
        "treated_units",
    )


def test_etwfe_regression_priors_from_data_scales_linearly():
    """Scaling y by 10 scales every scale-adaptive prior by 10. No sampling."""
    panel = etwfe_panel()
    X, y, _ = etwfe_inputs(panel, "dummy")

    model = ETWFERegression()
    base = model.priors_from_data(X, y)
    scaled = model.priors_from_data(X, {"y": y["y"] * 10})

    for name in ("sd_a", "sd_bt", "sd_dev"):
        assert scaled[name].parameters["sigma"] == pytest.approx(
            10 * base[name].parameters["sigma"]
        )
    for name in ("g_u", "g_t", "tau_bar", "beta", "beta_t_dummy", "alpha_dummy"):
        assert scaled[name].parameters["sigma"] == pytest.approx(
            10 * base[name].parameters["sigma"]
        )
    assert scaled["mu_a"].parameters["mu"] == pytest.approx(
        10 * base["mu_a"].parameters["mu"]
    )
    assert scaled["mu_a"].parameters["sigma"] == pytest.approx(
        10 * base["mu_a"].parameters["sigma"]
    )
    assert scaled["y_hat"].parameters["sigma"].parameters["sigma"] == pytest.approx(
        10 * base["y_hat"].parameters["sigma"].parameters["sigma"]
    )


def test_etwfe_regression_scale_adaptive_priors_are_not_in_default_priors():
    """Scale-adaptive priors live only in priors_from_data.

    Keeping the two sets disjoint means the defaults -> data-derived -> user
    merge in ``PyMCModel.build`` never has to arbitrate between them.
    """
    scale_adaptive = {
        "alpha_dummy",
        "beta_t_dummy",
        "mu_a",
        "sd_a",
        "sd_bt",
        "g_u",
        "g_t",
        "tau_bar",
        "sd_dev",
        "beta",
        "y_hat",
    }
    assert scale_adaptive.isdisjoint(ETWFERegression.default_priors)


def test_etwfe_regression_user_priors_win_over_data_driven():
    """A user-supplied prior survives the merge performed inside build()."""
    panel = etwfe_panel()
    custom = Prior("Normal", mu=0, sigma=0.123, dims="ev")
    model = ETWFERegression(priors={"tau_bar": custom})
    model.build_mapping(*etwfe_inputs(panel, "dummy"))
    assert model.priors["tau_bar"] is custom


def test_etwfe_regression_rejects_array_inputs():
    """ETWFE needs the panel arrays, so plain-array fit and build are refused."""
    panel = etwfe_panel()
    model = ETWFERegression()
    with pytest.raises(TypeError, match="only accepts mapping inputs"):
        model.fit(panel["X"], panel["y"], panel["coords"])
    with pytest.raises(TypeError, match="dictionaries mapping strings"):
        model.build_mapping(panel["X"], panel["y"], panel["coords"])  # type: ignore[arg-type]


def test_etwfe_regression_rejects_missing_index_array():
    """A mapping without one of the required panel arrays names what is missing."""
    panel = etwfe_panel()
    X, y, coords = etwfe_inputs(panel, "dummy", ev_idx=None)
    with pytest.raises(ValueError, match="missing \\['ev_idx'\\]"):
        ETWFERegression().build_mapping(X, y, coords)


def test_etwfe_regression_mundlak_requires_both_treatment_means():
    """Supplying only one Mundlak mean is rejected rather than read as dummy."""
    panel = etwfe_panel()
    X, y, coords = etwfe_inputs(panel, "mundlak", dbar_time=None)
    model = ETWFERegression()
    with pytest.raises(ValueError, match="requires both dbar_unit and dbar_time"):
        model.build_mapping(X, y, coords)
    assert not model._built


@pytest.mark.parametrize(
    "mutate, match",
    [
        (lambda w: w * -1.0, "non-negative"),
        (lambda w: w * 2.0, "must sum to 1.0"),
    ],
)
def test_etwfe_regression_rejects_malformed_att_weights(mutate, match):
    """Negative or non-normalised ATT weights are rejected before model build."""
    panel = etwfe_panel()
    X, y, coords = etwfe_inputs(
        panel, "dummy", att_weights=mutate(np.asarray(panel["att_weights"]))
    )
    model = ETWFERegression()
    with pytest.raises(ValueError, match=match):
        model.build_mapping(X, y, coords)
    assert not model._built


def test_etwfe_regression_rejects_weight_on_unoccupied_cell():
    """Weight on a cell with no in-scope observation is rejected.

    The in-model ``att`` sums ``tau * att_weights`` over the whole surface, and
    unoccupied cells carry a prior-only ``tau``. Putting weight there would
    silently leak the prior into the headline estimand.
    """
    panel = etwfe_panel()
    weights = np.zeros_like(np.asarray(panel["att_weights"], dtype=float))
    # Move all the mass onto the last cell, then make sure nothing loads on it.
    weights[-1, -1] = 1.0
    effect = np.asarray(panel["effect_indicator"], dtype=float).copy()
    last_cell = (np.asarray(panel["cohort_idx"]) == weights.shape[0] - 1) & (
        np.asarray(panel["ev_idx"]) == weights.shape[1] - 1
    )
    effect[last_cell] = 0.0

    X, y, coords = etwfe_inputs(
        panel, "dummy", att_weights=weights, effect_indicator=effect
    )
    with pytest.raises(ValueError, match="no in-scope observation"):
        ETWFERegression().build_mapping(X, y, coords)


def test_etwfe_regression_mu_is_exact_given_known_parameters():
    """The mu graph must equal alpha[u] + beta_t[t] + E * tau[g, k], exactly.

    This is the highest-value structural test: it substitutes known constants for
    the free random variables with ``pm.do`` and evaluates the resulting graph, so
    every fancy-indexing bug shows up with no MCMC at all. ``build_mapping``
    constructs the graph without sampling.
    """
    panel = etwfe_panel()
    model = ETWFERegression()
    model.build_mapping(*etwfe_inputs(panel, "dummy"))

    alpha = np.array([1.0, -2.0, 0.5, 3.0])
    beta_t = np.array([0.1, -0.4, 0.3, 0.0, -0.2])
    tau = np.array([[1.0, 2.0, 3.0], [-1.0, -2.0, -3.0]])
    # tau = tau_bar + sd_dev * dev, so tau_bar = 0 and sd_dev = 1 pins tau == dev
    pinned = pm.do(
        model,
        {
            "alpha": alpha,
            "beta_t": beta_t,
            "tau_bar": np.zeros(len(ETWFE_EV_GRID)),
            "sd_dev": 1.0,
            "dev": tau,
        },
    )

    mu = pinned["mu"].eval()
    expected = (
        alpha[panel["unit_idx"]]
        + beta_t[panel["time_idx"]]
        + panel["effect_indicator"] * tau[panel["cohort_idx"], panel["ev_idx"]]
    )
    assert mu.shape == (len(expected), 1)
    np.testing.assert_allclose(mu[:, 0], expected, rtol=0, atol=1e-12)

    # And the in-model ATT is exactly the weighted sum of the tau surface
    np.testing.assert_allclose(
        pinned["att"].eval(),
        float((tau * panel["att_weights"]).sum()),
        rtol=0,
        atol=1e-12,
    )


def test_etwfe_regression_mu_includes_mundlak_and_covariate_terms():
    """Under mundlak with covariates, mu picks up g_u, g_t and X @ beta."""
    panel = etwfe_panel(n_covariates=2)
    model = ETWFERegression()
    model.build_mapping(*etwfe_inputs(panel, "mundlak"))

    alpha = np.array([1.0, -2.0, 0.5, 3.0])
    beta_t = np.array([0.1, -0.4, 0.3, 0.0, -0.2])
    tau = np.array([[1.0, 2.0, 3.0], [-1.0, -2.0, -3.0]])
    g_u, g_t = 0.7, -0.3
    beta = np.array([[2.0, -1.5]])

    pinned = pm.do(
        model,
        {
            "mu_a": 0.0,
            "sd_a": 1.0,
            "a_z": alpha,
            "beta_t": beta_t,
            "tau_bar": np.zeros(len(ETWFE_EV_GRID)),
            "sd_dev": 1.0,
            "dev": tau,
            "g_u": g_u,
            "g_t": g_t,
            "beta": beta,
        },
    )

    expected = (
        alpha[panel["unit_idx"]]
        + beta_t[panel["time_idx"]]
        + g_u * panel["dbar_unit"]
        + g_t * panel["dbar_time"]
        + panel["effect_indicator"] * tau[panel["cohort_idx"], panel["ev_idx"]]
        + panel["X"].values @ beta[0]
    )
    np.testing.assert_allclose(pinned["mu"].eval()[:, 0], expected, rtol=0, atol=1e-12)


# ---------------------------------------------------------------------------
# Third-pass review: pinned prior-phase defaults, clone carriage, rebuild guard
# ---------------------------------------------------------------------------


def test_default_prior_sample_kwargs_are_pinned():
    """The documented default (draws=500 + posterior seed) is load-bearing."""
    model = cp.pymc_models.LinearRegression(sample_kwargs={"random_seed": 7})
    assert model.prior_sample_kwargs == {"draws": 500, "random_seed": 7}
    explicit = cp.pymc_models.LinearRegression(prior_sample_kwargs={"draws": 42})
    assert explicit.prior_sample_kwargs == {"draws": 42}


def test_clone_carries_prior_sample_kwargs():
    """_clone() must forward prior_sample_kwargs, not silently re-default."""
    model = cp.pymc_models.LinearRegression(
        sample_kwargs={"draws": 9},
        prior_sample_kwargs={"draws": 123, "random_seed": 5},
    )
    cloned = model._clone()
    assert cloned.prior_sample_kwargs == {"draws": 123, "random_seed": 5}
    assert cloned.sample_kwargs == {"draws": 9}


def test_clone_carries_prior_sample_kwargs_on_overriding_backends():
    """The BBETS/StateSpace _clone overrides forward the setting too."""
    from causalpy.tests.test_timeseries_model_coverage import MockComponent

    bbets = cp.pymc_models.BayesianBasisExpansionTimeSeries(
        trend_component=MockComponent(),
        seasonality_component=MockComponent(),
        sample_kwargs={"draws": 9},
        prior_sample_kwargs={"draws": 321, "random_seed": 6},
    )
    assert bbets._clone().prior_sample_kwargs == {"draws": 321, "random_seed": 6}

    ss = cp.pymc_models.StateSpaceTimeSeries(
        sample_kwargs={"draws": 9},
        prior_sample_kwargs={"draws": 321, "random_seed": 6},
    )
    assert ss._clone().prior_sample_kwargs == {"draws": 321, "random_seed": 6}


def test_rebuild_with_same_inputs_is_noop_and_changed_inputs_raise():
    """build() is idempotent for identical inputs and loud about changes."""
    rng = np.random.default_rng(0)
    X = xr.DataArray(
        rng.normal(size=(10, 2)),
        dims=["obs_ind", "coeffs"],
        coords={"obs_ind": np.arange(10), "coeffs": ["a", "b"]},
    )
    y = xr.DataArray(
        rng.normal(size=(10, 1)),
        dims=["obs_ind", "treated_units"],
        coords={"obs_ind": np.arange(10), "treated_units": ["unit_0"]},
    )
    model = cp.pymc_models.LinearRegression()
    model.build(X=X, y=y)
    # Same inputs: idempotent no-op.
    model.build(X=X, y=y)
    assert model._built
    # Same shape, different values: rejected instead of silently ignored.
    changed = y * 1000.0
    with pytest.raises(RuntimeError, match="already built with different inputs"):
        model.build(X=X, y=changed)
