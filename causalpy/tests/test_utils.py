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
"""
Tests for utility functions
"""

from types import SimpleNamespace

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import xarray as xr

import causalpy as cp
import causalpy.pymc_forecast_models as pymc_forecast_models
import causalpy.pymc_models as pymc_models
from causalpy.utils import (
    _bayesian_r2_score,
    _is_variable_dummy_coded,
    _series_has_2_levels,
    check_convex_hull_violation,
    extract_lift_for_mmm,
    get_interaction_terms,
    plot_correlations,
    round_num,
)


def test_bayesian_r2_score_matches_arviz_022():
    """Bayesian R-squared matches the seeded upstream ArviZ regression."""
    x = np.linspace(0, 1, 100)
    random_state = np.random.RandomState(0)
    y_true = random_state.normal(x, 1)
    y_pred = x + random_state.randn(300, 100)

    result = _bayesian_r2_score(y_true, y_pred)

    expected = pd.Series(
        [0.34799324897794087, 0.0286823512640429], index=["r2", "r2_std"]
    )
    pd.testing.assert_series_equal(result, expected, rtol=1e-14, atol=0.0)


def test_bayesian_r2_score_constant_input_warns_and_returns_nan():
    """Degenerate constant inputs retain ArViZ's warning and NaN results."""
    y_true = np.ones(3)
    y_pred = np.ones((2, 3))

    with pytest.warns(RuntimeWarning, match="invalid value encountered in divide"):
        result = _bayesian_r2_score(y_true, y_pred)

    expected = pd.Series([np.nan, np.nan], index=["r2", "r2_std"])
    pd.testing.assert_series_equal(result, expected)


@pytest.mark.parametrize(
    ("model_module", "score_method"),
    [
        (pymc_models, pymc_models.PyMCModel.score),
        (pymc_forecast_models, pymc_forecast_models.PyMCForecastModel.score),
    ],
    ids=["pymc-model", "pymc-forecast-model"],
)
def test_model_score_uses_draw_wise_bayesian_r2(
    monkeypatch, model_module, score_method
):
    """Both model score methods preserve the per-unit Bayesian R-squared output."""
    x = np.linspace(0, 1, 100)

    unit_0_random_state = np.random.RandomState(0)
    unit_0_y = unit_0_random_state.normal(x, 1)
    unit_0_pred = x + unit_0_random_state.randn(300, 100)

    unit_1_random_state = np.random.RandomState(1)
    unit_1_y = unit_1_random_state.normal(-x, 0.5)
    unit_1_pred = -x + 1.5 * unit_1_random_state.randn(300, 100)

    treated_units = ["unit_0", "unit_1"]
    y = xr.DataArray(
        np.column_stack((unit_0_y, unit_1_y)),
        dims=("obs_ind", "treated_units"),
        coords={"obs_ind": np.arange(100), "treated_units": treated_units},
    )
    mu = xr.DataArray(
        np.stack((unit_0_pred.T, unit_1_pred.T), axis=1),
        dims=("obs_ind", "treated_units", "sample"),
        coords={
            "obs_ind": np.arange(100),
            "treated_units": treated_units,
            "sample": np.arange(300),
        },
    )

    monkeypatch.setattr(model_module.az, "extract", lambda *args, **kwargs: mu)

    class DummyPredictor:
        def predict(self, X):
            return None

    result = score_method(DummyPredictor(), X=None, y=y)

    expected = pd.Series(
        [
            0.34799324897794087,
            0.0286823512640429,
            0.4898352905573437,
            0.01679067148443987,
        ],
        index=[
            "unit_0_r2",
            "unit_0_r2_std",
            "unit_1_r2",
            "unit_1_r2_std",
        ],
    )
    pd.testing.assert_series_equal(result, expected, rtol=1e-14, atol=0.0)


def test_dummy_coding():
    """Test if the function to check if a variable is dummy coded works correctly"""
    assert _is_variable_dummy_coded(pd.Series([False, True, False, True])) is True
    assert _is_variable_dummy_coded(pd.Series([False, True, False, "frog"])) is False
    assert _is_variable_dummy_coded(pd.Series([0, 0, 1, 0, 1])) is True
    assert _is_variable_dummy_coded(pd.Series([0, 0, 1, 0, 2])) is False
    assert _is_variable_dummy_coded(pd.Series([0, 0.5, 1, 0, 1])) is False


def test_2_level_series():
    """Test if the function to check if a variable has 2 levels works correctly"""
    assert _series_has_2_levels(pd.Series(["a", "a", "b"])) is True
    assert _series_has_2_levels(pd.Series(["a", "a", "b", "c"])) is False
    assert _series_has_2_levels(pd.Series(["coffee", "tea", "coffee"])) is True
    assert _series_has_2_levels(pd.Series(["water", "tea", "coffee"])) is False
    assert _series_has_2_levels(pd.Series([0, 1, 0, 1])) is True
    assert _series_has_2_levels(pd.Series([0, 1, 0, 2])) is False


def test_round_num():
    """Test if the function to round numbers works correctly"""
    assert round_num(0.12345, None) == "0.12"
    assert round_num(0.12345, 0) == "0.1"
    assert round_num(0.12345, 1) == "0.1"
    assert round_num(0.12345, 2) == "0.12"
    assert round_num(0.12345, 3) == "0.123"
    assert round_num(0.12345, 4) == "0.1235"
    assert round_num(0.12345, 5) == "0.12345"
    assert round_num(0.12345, 6) == "0.12345"
    assert round_num(123.456, None) == "123"
    assert round_num(123.456, 1) == "123"
    assert round_num(123.456, 2) == "123"
    assert round_num(123.456, 3) == "123"
    assert round_num(123.456, 4) == "123.5"
    assert round_num(123.456, 5) == "123.46"
    assert round_num(123.456, 6) == "123.456"
    assert round_num(123.456, 7) == "123.456"


@pytest.mark.parametrize(
    ("value", "round_to", "expected"),
    [
        (99.7, 2, "100"),
        (-99.7, 2, "-100"),
        (999.6, None, "1000"),
        (9.97, 1, "10"),
        (9999.7, 2, "10000"),
        (xr.DataArray(99.7), 2, "100"),
    ],
)
def test_round_num_carries_into_new_integer_digit(value, round_to, expected):
    assert round_num(value, round_to) == expected


@pytest.mark.parametrize(
    ("value", "round_to", "expected"),
    [
        (99.4, 2, "99"),
        (-99.4, 2, "-99"),
        (999.4, None, "999"),
        (9.49, 1, "9"),
        (0.997, 2, "1"),
        (0, None, "0"),
        (np.float32(999999.9375), 2, "999999.9"),
    ],
)
def test_round_num_preserves_format_without_carry(value, round_to, expected):
    assert round_num(value, round_to) == expected


def test_get_interaction_terms():
    """Test if the function to extract interaction terms from formulas works correctly"""
    # No interaction terms
    assert get_interaction_terms("y ~ x1 + x2 + x3") == []
    assert get_interaction_terms("y ~ 1 + x1 + x2") == []

    # Single interaction term with '*'
    assert get_interaction_terms("y ~ x1 + x2*x3") == ["x2*x3"]
    assert get_interaction_terms("y ~ 1 + group*post_treatment") == [
        "group*post_treatment"
    ]

    # Single interaction term with ':'
    assert get_interaction_terms("y ~ x1 + x2:x3") == ["x2:x3"]
    assert get_interaction_terms("y ~ 1 + group:post_treatment") == [
        "group:post_treatment"
    ]

    # Multiple interaction terms
    assert get_interaction_terms("y ~ x1*x2 + x3*x4") == ["x1*x2", "x3*x4"]
    assert get_interaction_terms("y ~ a:b + c*d") == ["a:b", "c*d"]

    # Three-way interaction
    assert get_interaction_terms("y ~ x1*x2*x3") == ["x1*x2*x3"]
    assert get_interaction_terms("y ~ a:b:c") == ["a:b:c"]

    # Formula with spaces (should be handled correctly)
    assert get_interaction_terms("y ~ x1 + x2 * x3") == ["x2*x3"]
    assert get_interaction_terms("y ~ 1 + group * post_treatment") == [
        "group*post_treatment"
    ]

    # Mixed main effects and interactions
    assert get_interaction_terms("y ~ 1 + x1 + x2 + x1*x2") == ["x1*x2"]
    assert get_interaction_terms("y ~ x1 + x2*x3 + x4") == ["x2*x3"]

    # Formula with subtraction (edge case)
    assert get_interaction_terms("y ~ x1*x2 - x3") == ["x1*x2"]


def test_check_convex_hull_violation_passes():
    """Test convex hull check when treated series is within control range"""
    # Treated series is within the range of controls at all time points
    treated = np.array([1.0, 2.0, 3.0])
    controls = np.array([[0.5, 1.5], [1.5, 2.5], [2.5, 3.5]])

    result = check_convex_hull_violation(treated, controls)

    assert result["passes"] is True
    assert result["n_violations"] == 0
    assert result["pct_above"] == 0.0
    assert result["pct_below"] == 0.0


def test_check_convex_hull_violation_above():
    """Test convex hull check when treated series is above control range"""
    # Treated series is above the control range for some points
    treated = np.array([5.0, 2.0, 3.0])
    controls = np.array([[0.5, 1.5], [1.5, 2.5], [2.5, 3.5]])

    result = check_convex_hull_violation(treated, controls)

    assert result["passes"] is False
    assert result["n_violations"] == 1
    assert result["pct_above"] == 100.0 / 3
    assert result["pct_below"] == 0.0


def test_check_convex_hull_violation_below():
    """Test convex hull check when treated series is below control range"""
    # Treated series is below the control range for some points
    treated = np.array([1.0, 0.5, 3.0])
    controls = np.array([[1.5, 2.5], [1.5, 2.5], [2.5, 3.5]])

    result = check_convex_hull_violation(treated, controls)

    assert result["passes"] is False
    assert result["n_violations"] == 2
    assert result["pct_above"] == 0.0
    assert result["pct_below"] == 200.0 / 3


def test_check_convex_hull_violation_both():
    """Test convex hull check when treated series is both above and below control range"""
    # Treated series is outside the control range in both directions
    treated = np.array([5.0, 0.5, 3.0])
    controls = np.array([[1.0, 2.0], [1.5, 2.5], [2.5, 3.5]])

    result = check_convex_hull_violation(treated, controls)

    assert result["passes"] is False
    assert result["n_violations"] == 2
    assert result["pct_above"] == 100.0 / 3
    assert result["pct_below"] == 100.0 / 3


def test_check_convex_hull_violation_boundary():
    """Test convex hull check when treated series is exactly on control boundaries"""
    # Treated series is exactly at the min and max of controls (should pass)
    treated = np.array([0.5, 2.5, 3.5])
    controls = np.array([[0.5, 1.5], [1.5, 2.5], [2.5, 3.5]])

    result = check_convex_hull_violation(treated, controls)

    assert result["passes"] is True
    assert result["n_violations"] == 0
    assert result["pct_above"] == 0.0
    assert result["pct_below"] == 0.0


def test_check_convex_hull_violation_empty_series():
    """Test convex hull check with empty arrays (no pre-intervention data)"""
    # Edge case: empty treated series (can occur when treatment_time is at start)
    treated = np.array([])
    controls = np.array([]).reshape(0, 3)  # 0 timepoints, 3 controls

    result = check_convex_hull_violation(treated, controls)

    # Should pass without error and return safe defaults
    assert result["passes"] is True
    assert result["n_violations"] == 0
    assert result["pct_above"] == 0.0
    assert result["pct_below"] == 0.0


# ============================================================================
# Tests for extract_lift_for_mmm
# ============================================================================


@pytest.fixture(scope="module")
def sc_result_single_unit():
    """Fixture for a SyntheticControl result with a single treated unit."""
    df = cp.load_data("sc")
    treatment_time = 70
    return cp.SyntheticControl(
        df,
        treatment_time,
        control_units=["a", "b", "c", "d", "e", "f", "g"],
        treated_units=["actual"],
        model=cp.pymc_models.WeightedSumFitter(
            sample_kwargs={
                "target_accept": 0.95,
                "random_seed": 42,
                "progressbar": False,
                "draws": 100,
                "tune": 100,
            }
        ),
    ).fit()


@pytest.fixture(scope="module")
def sc_result_multi_unit():
    """Fixture for a SyntheticControl result with multiple treated units."""
    df = cp.load_data("geolift_multi_cell")
    # Set the time column as index and convert to datetime
    df["time"] = pd.to_datetime(df["time"])
    df = df.set_index("time")
    treatment_time = pd.Timestamp("2020-01-05")
    return cp.SyntheticControl(
        df,
        treatment_time,
        control_units=["u1", "u2", "u3", "u4", "u5", "u6"],
        treated_units=["t1", "t2"],
        model=cp.pymc_models.WeightedSumFitter(
            sample_kwargs={
                "target_accept": 0.95,
                "random_seed": 42,
                "progressbar": False,
                "draws": 100,
                "tune": 100,
            }
        ),
    ).fit()


def _frozen_lift_impact() -> np.ndarray:
    """Post-period impacts with shape (chain, draw, obs_ind, treated_units).

    Two geos, two chains, and an uneven time path keep the mean of per-period
    means, the mean of per-period sums, and the raw standard deviation apart.
    """
    north = np.array(
        [
            [[1.0, 2.0, 9.0], [3.0, 5.0, 1.0]],
            [[0.0, 4.0, 2.0], [6.0, 1.0, 2.0]],
        ]
    )
    south = np.array(
        [
            [[10.0, 0.0, 1.0], [2.0, 2.0, 8.0]],
            [[4.0, 4.0, 4.0], [1.0, 0.0, 5.0]],
        ]
    )
    return np.stack([north, south], axis=-1)


def _expected_aggregated_lift(
    impact: np.ndarray, unit: int, aggregate: str
) -> tuple[float, float]:
    values = impact[:, :, :, unit]
    reduced = values.mean(axis=-1) if aggregate == "mean" else values.sum(axis=-1)
    return float(reduced.mean()), float(reduced.std())


def test_extract_lift_for_mmm_delta_y_matches_impact_aggregation():
    """delta_y and sigma follow the requested time aggregation of impact_post."""
    impact = _frozen_lift_impact()
    south, north = 1, 0
    south_mean, south_mean_sigma = _expected_aggregated_lift(impact, south, "mean")
    south_sum, _south_sum_sigma = _expected_aggregated_lift(impact, south, "sum")
    north_mean, _north_mean_sigma = _expected_aggregated_lift(impact, north, "mean")
    raw_sigma = float(impact[:, :, :, south].std())
    assert south_mean == pytest.approx(3.4166666666666665)
    assert south_sum == pytest.approx(10.25)
    assert south_mean != pytest.approx(south_sum)
    assert south_mean != pytest.approx(north_mean)
    assert south_mean != pytest.approx(float(impact[:, :, 0, south].mean()))
    assert south_mean_sigma != pytest.approx(raw_sigma)

    impact_post = xr.DataArray(
        impact,
        dims=["chain", "draw", "obs_ind", "treated_units"],
        coords={
            "chain": [0, 1],
            "draw": [0, 1],
            "obs_ind": [0, 1, 2],
            "treated_units": ["north", "south"],
        },
    )
    # Row order follows treated_units, which is not the array coordinate order.
    sc_result = SimpleNamespace(
        result=SimpleNamespace(impact_post=impact_post),
        treated_units=["south", "north"],
    )
    for aggregate, south_delta in (("mean", south_mean), ("sum", south_sum)):
        table = extract_lift_for_mmm(
            sc_result,
            channel="tv",
            x=0.0,
            delta_x=1.0,
            aggregate=aggregate,
        )
        assert list(table["geo"]) == ["south", "north"]
        for row, unit in ((0, south), (1, north)):
            delta_y, sigma = _expected_aggregated_lift(impact, unit, aggregate)
            assert table.iloc[row]["delta_y"] == pytest.approx(delta_y)
            assert table.iloc[row]["sigma"] == pytest.approx(sigma)
        assert table.iloc[0]["delta_y"] == pytest.approx(south_delta)
        assert table.iloc[0]["delta_y"] != pytest.approx(
            north_mean if aggregate == "mean" else south_mean
        )


def test_extract_lift_for_mmm_raises_for_ols():
    """Test that extract_lift_for_mmm raises an error for OLS models."""
    df = cp.load_data("sc")
    treatment_time = 70

    # Use sklearn model (OLS)
    from sklearn.linear_model import LinearRegression

    ols_result = cp.SyntheticControl(
        df,
        treatment_time,
        control_units=["a", "b", "c", "d", "e", "f", "g"],
        treated_units=["actual"],
        model=cp.create_causalpy_compatible_class(LinearRegression)(),
    ).fit()

    with pytest.raises(ValueError, match="Bayesian"):
        extract_lift_for_mmm(
            ols_result,
            channel="tv",
            x=0.0,
            delta_x=1000,
        )


# ============================================================================
# Tests for plot_correlations
# ============================================================================


@pytest.fixture
def panel_data():
    """Simple wide-format panel data for correlation tests."""
    rng = np.random.default_rng(0)
    n = 50
    base = np.sin(np.linspace(0, 4 * np.pi, n))
    return pd.DataFrame(
        {
            "A": base + rng.normal(0, 0.1, n),
            "B": base + rng.normal(0, 0.1, n),
            "C": -base + rng.normal(0, 0.1, n),
        }
    )


def test_plot_correlations_returns_matrix_and_axes(panel_data):
    corr, ax = plot_correlations(panel_data)
    assert isinstance(corr, pd.DataFrame)
    assert corr.shape == (3, 3)
    assert isinstance(ax, matplotlib.axes.Axes)
    plt.close("all")


def test_plot_correlations_diagonal_is_one(panel_data):
    corr, _ = plot_correlations(panel_data)
    np.testing.assert_allclose(np.diag(corr.values), 1.0)
    plt.close("all")


def test_plot_correlations_symmetric(panel_data):
    corr, _ = plot_correlations(panel_data)
    np.testing.assert_allclose(corr.values, corr.values.T)
    plt.close("all")


def test_plot_correlations_column_subset(panel_data):
    corr, _ = plot_correlations(panel_data, columns=["A", "B"])
    assert corr.shape == (2, 2)
    assert list(corr.columns) == ["A", "B"]
    plt.close("all")


def test_plot_correlations_custom_ax(panel_data):
    fig, provided_ax = plt.subplots()
    _, returned_ax = plot_correlations(panel_data, ax=provided_ax)
    assert returned_ax is provided_ax
    plt.close("all")


def test_plot_correlations_kwargs_forwarded(panel_data):
    corr, _ = plot_correlations(panel_data, annot=False, vmin=0)
    assert isinstance(corr, pd.DataFrame)
    plt.close("all")


# ============================================================================
# Tests for SyntheticControl._pre_treatment_correlations
# ============================================================================


def test_pre_treatment_correlations_single_unit(sc_result_single_unit):
    corrs = sc_result_single_unit._pre_treatment_correlations()
    assert "actual" in corrs
    assert 0 < corrs["actual"] <= 1.0


def test_pre_treatment_correlations_multi_unit(sc_result_multi_unit):
    corrs = sc_result_multi_unit._pre_treatment_correlations()
    assert set(corrs.keys()) == {"t1", "t2"}
    for r in corrs.values():
        assert -1 <= r <= 1


def test_summary_prints_correlation(sc_result_single_unit, capsys):
    sc_result_single_unit.summary()
    captured = capsys.readouterr()
    assert "Pre-treatment correlation" in captured.out
