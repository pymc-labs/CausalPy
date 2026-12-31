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
Tests for StaggeredDifferenceInDifferences experiment class.
"""

import warnings

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from matplotlib import pyplot as plt
from sklearn.linear_model import LinearRegression

import causalpy as cp
from causalpy.checks.pre_treatment_placebo import (
    PreTreatmentPlaceboCheck,
    _named_event_time,
)
from causalpy.data.simulate_data import generate_staggered_did_data
from causalpy.pipeline import PipelineContext

sample_kwargs = {"tune": 20, "draws": 20, "chains": 2, "cores": 2}


# ==============================================================================
# Integration Tests
# ==============================================================================


@pytest.mark.integration
def test_staggered_did_pymc(mock_pymc_sample):
    """
    Test StaggeredDifferenceInDifferences with PyMC model.

    Checks:
    1. Result is correct type
    2. Augmented data contains expected columns
    3. ATT tables are computed
    4. Plot can be generated
    """
    df = generate_staggered_did_data(
        n_units=30,
        n_time_periods=15,
        treatment_cohorts={5: 10, 10: 10},
        seed=42,
    )

    result = cp.StaggeredDifferenceInDifferences(
        df,
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treated_variable_name="treated",
        treatment_time_variable_name="treatment_time",
        model=cp.pymc_models.LinearRegression(sample_kwargs=sample_kwargs),
    ).fit()

    # Check result type
    assert isinstance(result, cp.StaggeredDifferenceInDifferences)

    # Check augmented data
    assert "G" in result.data.columns
    assert "event_time" in result.data.columns
    # Per-observation counterfactual draws live on the result bundle
    assert hasattr(result.result, "y_pred")

    # Check ATT tables exist
    assert hasattr(result.result, "att_group_time")
    assert hasattr(result.result, "att_event_time")
    assert len(result.result.att_event_time) > 0

    # Check ATT table columns for Bayesian
    assert "event_time" in result.result.att_event_time.columns
    assert "att" in result.result.att_event_time.columns
    assert "att_lower" in result.result.att_event_time.columns
    assert "att_upper" in result.result.att_event_time.columns

    # Check plot
    fig, ax = result.plot()
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


@pytest.mark.integration
def test_staggered_did_sklearn():
    """
    Test StaggeredDifferenceInDifferences with sklearn LinearRegression.
    """
    df = generate_staggered_did_data(
        n_units=30,
        n_time_periods=15,
        treatment_cohorts={5: 10, 10: 10},
        seed=42,
    )

    result = cp.StaggeredDifferenceInDifferences(
        df,
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treated_variable_name="treated",
        treatment_time_variable_name="treatment_time",
        model=LinearRegression(),
    ).fit()

    # Check result type
    assert isinstance(result, cp.StaggeredDifferenceInDifferences)

    # Check augmented data
    assert "G" in result.data.columns
    assert hasattr(result.result, "y_pred")

    # Check ATT tables
    assert len(result.result.att_event_time) > 0
    assert "event_time" in result.result.att_event_time.columns
    assert "att" in result.result.att_event_time.columns

    # Check plot
    fig, ax = result.plot()
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


@pytest.mark.integration
def test_staggered_did_recovers_known_effect_sklearn():
    """
    Test that StaggeredDifferenceInDifferences recovers known treatment effects.

    Uses synthetic data with known constant treatment effect.
    Uses sklearn model for numerical accuracy (mock PyMC doesn't do real MCMC).
    """
    # Generate data with known constant effect of 2.0
    constant_effect = 2.0
    df = generate_staggered_did_data(
        n_units=50,
        n_time_periods=20,
        treatment_cohorts={5: 15, 10: 15, 15: 10},
        treatment_effects={0: constant_effect, 1: constant_effect, 2: constant_effect},
        sigma=0.1,  # Low noise for better recovery
        seed=123,
    )

    result = cp.StaggeredDifferenceInDifferences(
        df,
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treated_variable_name="treated",
        treatment_time_variable_name="treatment_time",
        model=LinearRegression(),
    ).fit()

    # Check that recovered post-treatment effects are close to true effect
    # (with some tolerance for noise)
    # Note: att_event_time now includes pre-treatment placebo effects, so filter to post
    post_treatment = result.result.att_event_time[
        result.result.att_event_time["event_time"] >= 0
    ]
    avg_att = post_treatment["att"].mean()
    assert abs(avg_att - constant_effect) < 0.5, (
        f"Recovered ATT {avg_att:.2f} is too far from true effect {constant_effect}"
    )

    # Verify pre-treatment placebo effects are close to zero
    pre_treatment = result.result.att_event_time[
        result.result.att_event_time["event_time"] < 0
    ]
    if len(pre_treatment) > 0:
        avg_pre_att = pre_treatment["att"].mean()
        assert abs(avg_pre_att) < 0.5, (
            f"Pre-treatment placebo effect {avg_pre_att:.2f} should be close to zero"
        )


@pytest.mark.integration
@pytest.mark.parametrize("backend", ["ols", "pymc"])
def test_staggered_did_duplicate_index_matches_unique_index(backend):
    """Long-panel row labels must not align or expand outcome/prediction rows."""
    unique = (
        generate_staggered_did_data(
            n_units=6,
            n_time_periods=6,
            treatment_cohorts={2: 2, 4: 2},
            seed=314,
        )
        .sample(frac=1, random_state=17)
        .reset_index(drop=True)
    )
    unique["positive_y"] = np.exp(unique["y"] / 10)
    duplicated = unique.copy()
    duplicated.index = pd.Index(
        [f"period-{time}" for time in duplicated["time"]], name="caller_index"
    )
    original = duplicated.copy(deep=True)

    def fit(data):
        if backend == "ols":
            model = LinearRegression(fit_intercept=False)
        else:
            model = cp.pymc_models.LinearRegression(
                sample_kwargs={
                    "tune": 20,
                    "draws": 20,
                    "chains": 1,
                    "cores": 1,
                    "random_seed": 42,
                    "progressbar": False,
                    "compute_convergence_checks": False,
                },
                prior_sample_kwargs={"draws": 20, "random_seed": 42},
            )
        return cp.StaggeredDifferenceInDifferences(
            data,
            formula="np.log(positive_y) ~ 1 + C(unit) + C(time)",
            unit_variable_name="unit",
            time_variable_name="time",
            model=model,
        ).fit()

    expected = fit(unique)
    actual = fit(duplicated)
    groups = ["posterior", "prior"] if backend == "pymc" else ["posterior"]
    for group in groups:
        expected_bundle = (
            expected.result if group == "posterior" else expected.prior_result
        )
        actual_bundle = actual.result if group == "posterior" else actual.prior_result
        pd.testing.assert_frame_equal(
            actual_bundle.att_group_time, expected_bundle.att_group_time
        )
        pd.testing.assert_frame_equal(
            actual_bundle.att_event_time, expected_bundle.att_event_time
        )
        # A non-default interval exercises the Bayesian recomputation path,
        # including pre-treatment observations with repeated index labels.
        pd.testing.assert_frame_equal(
            actual.get_plot_data(group=group, hdi_prob=0.8),
            expected.get_plot_data(group=group, hdi_prob=0.8),
        )
        pd.testing.assert_frame_equal(
            actual._get_group_time_placebo_data(bundle=actual_bundle),
            expected._get_group_time_placebo_data(bundle=expected_bundle),
        )

    figures = []
    try:
        expected_fig, expected_axes = expected.plot_group_time(show=False)
        figures.append(expected_fig)
        actual_fig, actual_axes = actual.plot_group_time(show=False)
        figures.append(actual_fig)
        for actual_ax, expected_ax in zip(actual_axes, expected_axes, strict=True):
            for actual_line, expected_line in zip(
                actual_ax.lines, expected_ax.lines, strict=True
            ):
                np.testing.assert_allclose(
                    actual_line.get_xydata(), expected_line.get_xydata()
                )
    finally:
        for figure in figures:
            plt.close(figure)

    pd.testing.assert_frame_equal(duplicated, original)
    pd.testing.assert_index_equal(actual.data.index, original.index.rename("obs_ind"))


@pytest.mark.integration
@pytest.mark.parametrize("plot_method", ["plot", "plot_group_time"])
def test_staggered_did_prior_plot_honors_probability_and_figsize(plot_method):
    """Prior bands and figure dimensions respond to the public plot controls."""
    data = generate_staggered_did_data(
        n_units=4, n_time_periods=5, treatment_cohorts={2: 2}, seed=42
    )
    experiment = cp.StaggeredDifferenceInDifferences(
        data,
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        model=cp.pymc_models.LinearRegression(
            prior_sample_kwargs={"draws": 40, "random_seed": 42}
        ),
    )
    experiment.sample_prior_predictive()

    widths = []
    for probability in (0.9, 0.3):
        fig, axes = getattr(experiment, plot_method)(
            group="prior", hdi_prob=probability, figsize=(3, 2), show=False
        )
        try:
            fig.canvas.draw()
            np.testing.assert_allclose(fig.get_size_inches(), (3, 2))
            vertices = axes[0].collections[0].get_paths()[0].vertices
            widths.append(
                [
                    np.ptp(vertices[vertices[:, 0] == period, 1])
                    for period in sorted(data["time"].unique())
                ]
            )
        finally:
            plt.close(fig)

    assert np.all(np.asarray(widths[1]) < np.asarray(widths[0]))


# ==============================================================================
# Unit Tests - Input Validation
# ==============================================================================


def test_staggered_did_missing_unit_column():
    """Test that missing unit column raises DataException."""
    df = pd.DataFrame(
        {
            "time": [0, 1, 2, 0, 1, 2],
            "treated": [0, 0, 1, 0, 0, 0],
            "y": [1, 2, 3, 1, 2, 2],
        }
    )

    with pytest.raises(cp.custom_exceptions.DataException, match="unit"):
        cp.StaggeredDifferenceInDifferences(
            df,
            formula="y ~ 1 + C(time)",
            unit_variable_name="unit",  # Does not exist
            time_variable_name="time",
            model=LinearRegression(),
        )


def test_staggered_did_missing_time_column():
    """Test that missing time column raises DataException."""
    df = pd.DataFrame(
        {
            "unit": [0, 0, 0, 1, 1, 1],
            "treated": [0, 0, 1, 0, 0, 0],
            "y": [1, 2, 3, 1, 2, 2],
        }
    )

    with pytest.raises(cp.custom_exceptions.DataException, match="time"):
        cp.StaggeredDifferenceInDifferences(
            df,
            formula="y ~ 1 + C(unit)",
            unit_variable_name="unit",
            time_variable_name="time",  # Does not exist
            model=LinearRegression(),
        )


def test_staggered_did_missing_treated_column():
    """Test that missing treated column raises DataException."""
    df = pd.DataFrame(
        {
            "unit": [0, 0, 0, 1, 1, 1],
            "time": [0, 1, 2, 0, 1, 2],
            "y": [1, 2, 3, 1, 2, 2],
        }
    )

    with pytest.raises(cp.custom_exceptions.DataException, match="treated"):
        cp.StaggeredDifferenceInDifferences(
            df,
            formula="y ~ 1 + C(unit) + C(time)",
            unit_variable_name="unit",
            time_variable_name="time",
            treated_variable_name="treated",  # Does not exist
            model=LinearRegression(),
        )


def test_staggered_did_non_absorbing_treatment():
    """Test that non-absorbing treatment raises DataException."""
    # Create data where unit 0 switches treatment off (not absorbing)
    df = pd.DataFrame(
        {
            "unit": [0, 0, 0, 0, 1, 1, 1, 1],
            "time": [0, 1, 2, 3, 0, 1, 2, 3],
            "treated": [0, 1, 0, 1, 0, 0, 0, 0],  # Unit 0 switches back to 0
            "y": [1, 2, 3, 4, 1, 2, 2, 3],
        }
    )

    with pytest.raises(cp.custom_exceptions.DataException, match="absorbing"):
        cp.StaggeredDifferenceInDifferences(
            df,
            formula="y ~ 1 + C(unit) + C(time)",
            unit_variable_name="unit",
            time_variable_name="time",
            treated_variable_name="treated",
            model=LinearRegression(),
        )


def test_staggered_did_formula_missing_outcome():
    """Test that formula with missing outcome raises FormulaException."""
    df = generate_staggered_did_data(
        n_units=30, n_time_periods=10, treatment_cohorts={5: 10}, seed=42
    )

    with pytest.raises(cp.custom_exceptions.FormulaException):
        cp.StaggeredDifferenceInDifferences(
            df,
            formula="nonexistent_y ~ 1 + C(unit) + C(time)",
            unit_variable_name="unit",
            time_variable_name="time",
            treated_variable_name="treated",
            model=LinearRegression(),
        )


def test_staggered_did_accepts_transformed_outcome():
    """Treatment effects use the outcome vector evaluated by Patsy."""
    df = generate_staggered_did_data(
        n_units=10, n_time_periods=8, treatment_cohorts={4: 5}, seed=42
    )
    df["positive_y"] = np.exp(df["y"] / 10)

    result = cp.StaggeredDifferenceInDifferences(
        df,
        formula="np.log(positive_y) ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treated_variable_name="treated",
        model=LinearRegression(),
    ).fit()

    np.testing.assert_allclose(
        result._observed_outcome.to_numpy(), np.log(df["positive_y"])
    )
    assert result.outcome_variable_name == "np.log(positive_y)"
    assert result.result.att_event_time["att"].notna().any()
    assert not result._get_group_time_placebo_data(bundle=result.result).empty


def test_staggered_did_bayesian_plot_data_accepts_transformed_outcome(
    mock_pymc_sample,
):
    """Bayesian placebo and plotting paths use Patsy's observed response."""
    df = generate_staggered_did_data(
        n_units=10, n_time_periods=8, treatment_cohorts={4: 5}, seed=42
    )
    df["positive_y"] = np.exp(df["y"] / 10)

    result = cp.StaggeredDifferenceInDifferences(
        df,
        formula="np.log(positive_y) ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treated_variable_name="treated",
        model=cp.pymc_models.LinearRegression(sample_kwargs=sample_kwargs),
    ).fit()

    assert not result._get_group_time_placebo_data(bundle=result.result).empty
    assert not result.get_plot_data(hdi_prob=0.8).empty


# ==============================================================================
# Unit Tests - Core Functionality
# ==============================================================================


def test_no_treated_in_training_set():
    """Verify that no treated observations enter the training set."""
    df = generate_staggered_did_data(
        n_units=20,
        n_time_periods=10,
        treatment_cohorts={5: 10},
        seed=42,
    )

    result = cp.StaggeredDifferenceInDifferences(
        df,
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treated_variable_name="treated",
        model=LinearRegression(),
    )

    # Check that training set only contains untreated observations
    # The untreated observations are marked in data["_is_untreated"]
    training_mask = result.data["_is_untreated"]
    treated_in_training = result.data.loc[training_mask, "treated"].sum()

    assert treated_in_training == 0, (
        f"Found {treated_in_training} treated observations in training set"
    )


def test_never_treated_and_not_yet_treated_as_controls():
    """Verify both never-treated and not-yet-treated units are used as controls."""
    # Create data with:
    # - 5 never-treated units
    # - 5 units treated at time 5
    df = generate_staggered_did_data(
        n_units=10,
        n_time_periods=10,
        treatment_cohorts={5: 5},  # 5 treated, 5 never-treated
        seed=42,
    )

    result = cp.StaggeredDifferenceInDifferences(
        df,
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treated_variable_name="treated",
        treatment_time_variable_name="treatment_time",
        model=LinearRegression(),
    )

    # Check never-treated units are in training set (all periods)
    never_treated = result.data[result.data["G"] == np.inf]
    assert all(never_treated["_is_untreated"]), (
        "Never-treated units should all be in training set"
    )

    # Check not-yet-treated observations are in training set
    eventually_treated = result.data[result.data["G"] != np.inf]
    pre_treatment = eventually_treated[
        eventually_treated["time"] < eventually_treated["G"]
    ]
    assert all(pre_treatment["_is_untreated"]), (
        "Pre-treatment periods for eventually-treated units should be in training set"
    )


def test_treatment_time_inference():
    """Test that treatment time is correctly inferred from treated column."""
    df = pd.DataFrame(
        {
            "unit": [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2],
            "time": [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3],
            "treated": [0, 0, 1, 1, 0, 1, 1, 1, 0, 0, 0, 0],
            "y": [1, 2, 5, 6, 1, 4, 5, 6, 1, 2, 2, 3],
        }
    )

    result = cp.StaggeredDifferenceInDifferences(
        df,
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treated_variable_name="treated",
        model=LinearRegression(),
    )

    # Check treatment times
    assert result.data.loc[result.data["unit"] == 0, "G"].iloc[0] == 2
    assert result.data.loc[result.data["unit"] == 1, "G"].iloc[0] == 1
    assert result.data.loc[result.data["unit"] == 2, "G"].iloc[0] == np.inf


def test_event_time_computation():
    """Test that event time is correctly computed."""
    df = pd.DataFrame(
        {
            "unit": [0, 0, 0, 0, 1, 1, 1, 1],
            "time": [0, 1, 2, 3, 0, 1, 2, 3],
            "treated": [0, 0, 1, 1, 0, 0, 0, 0],
            "treatment_time": [2, 2, 2, 2, np.inf, np.inf, np.inf, np.inf],
            "y": [1, 2, 5, 6, 1, 2, 2, 3],
        }
    )

    result = cp.StaggeredDifferenceInDifferences(
        df,
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treatment_time_variable_name="treatment_time",
        model=LinearRegression(),
    )

    # Check event times for unit 0 (treated at time 2)
    unit0_data = result.data[result.data["unit"] == 0]
    expected_event_times = [-2, -1, 0, 1]  # time - G = time - 2
    actual_event_times = unit0_data["event_time"].tolist()
    assert actual_event_times == expected_event_times

    # Check event times for never-treated unit 1 (should be NaN)
    unit1_data = result.data[result.data["unit"] == 1]
    assert all(pd.isna(unit1_data["event_time"]))


def test_event_window_filtering():
    """Test that event_window parameter correctly filters event-time ATTs."""
    df = generate_staggered_did_data(
        n_units=30,
        n_time_periods=15,
        treatment_cohorts={5: 15},
        seed=42,
    )

    result = cp.StaggeredDifferenceInDifferences(
        df,
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treated_variable_name="treated",
        event_window=(-2, 3),  # Only event times -2 to 3
        model=LinearRegression(),
    ).fit()

    # Check that event times are within window
    event_times = result.result.att_event_time["event_time"].values
    assert all(event_times >= -2), "Event times should be >= -2"
    assert all(event_times <= 3), "Event times should be <= 3"


def test_staggered_did_unbalanced_panel():
    """Test that StaggeredDifferenceInDifferences handles unbalanced panel data.

    Verifies that the implementation correctly handles panels where units are not
    observed in all time periods. This tests the fix for summary() which previously
    assumed balanced panels when counting never-treated units.
    """
    # Generate balanced panel
    df = generate_staggered_did_data(
        n_units=20, n_time_periods=10, treatment_cohorts={5: 10}, seed=42
    )

    # Create unbalanced panel by dropping some observations randomly
    rng = np.random.default_rng(123)
    drop_mask = rng.random(len(df)) < 0.1  # Drop ~10% of observations
    df_unbalanced = df[~drop_mask].reset_index(drop=True)

    # Verify we actually have unbalanced data
    obs_per_unit = df_unbalanced.groupby("unit").size()
    assert obs_per_unit.nunique() > 1, "Panel should be unbalanced"

    # Run experiment - should not error
    result = cp.StaggeredDifferenceInDifferences(
        df_unbalanced,
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treated_variable_name="treated",
        treatment_time_variable_name="treatment_time",
        model=LinearRegression(),
    ).fit()

    # Basic sanity checks
    assert result.result.att_event_time is not None
    assert len(result.result.att_event_time) > 0

    # Verify summary runs without error (this exercises the fixed counting logic)
    result.summary()


# ==============================================================================
# Unit Tests - Summary and Reporting
# ==============================================================================


def test_staggered_did_summary():
    """Test that summary() runs without error."""
    df = generate_staggered_did_data(
        n_units=30, n_time_periods=10, treatment_cohorts={5: 10, 8: 10}, seed=42
    )

    result = cp.StaggeredDifferenceInDifferences(
        df,
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treated_variable_name="treated",
        model=LinearRegression(),
    ).fit()

    # Should not raise
    result.summary()


def test_staggered_did_get_plot_data():
    """Test get_plot_data methods return expected data."""
    df = generate_staggered_did_data(
        n_units=30, n_time_periods=10, treatment_cohorts={5: 10, 8: 10}, seed=42
    )

    result = cp.StaggeredDifferenceInDifferences(
        df,
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treated_variable_name="treated",
        model=LinearRegression(),
    ).fit()

    plot_data = result.get_plot_data()

    assert isinstance(plot_data, pd.DataFrame)
    assert "event_time" in plot_data.columns
    assert "att" in plot_data.columns


@pytest.mark.integration
def test_staggered_did_effect_summary(mock_pymc_sample):
    """Test effect_summary() for staggered DiD."""
    df = generate_staggered_did_data(
        n_units=30, n_time_periods=10, treatment_cohorts={5: 10, 8: 10}, seed=42
    )

    result = cp.StaggeredDifferenceInDifferences(
        df,
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treated_variable_name="treated",
        model=cp.pymc_models.LinearRegression(sample_kwargs=sample_kwargs),
    ).fit()

    summary = result.effect_summary()

    assert hasattr(summary, "table")
    assert hasattr(summary, "text")
    assert isinstance(summary.table, pd.DataFrame)
    assert isinstance(summary.text, str)
    assert "Staggered DiD" in summary.text


@pytest.mark.integration
def test_staggered_did_hdi_prob_stored_and_reported(mock_pymc_sample):
    """Plot aggregation stores 0.94; effect_summary follows 1 - alpha."""
    df = generate_staggered_did_data(
        n_units=30, n_time_periods=10, treatment_cohorts={5: 10, 8: 10}, seed=42
    )

    result = cp.StaggeredDifferenceInDifferences(
        df,
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treated_variable_name="treated",
        model=cp.pymc_models.LinearRegression(sample_kwargs=sample_kwargs),
    ).fit()

    assert hasattr(result.result, "hdi_prob"), (
        "Bayesian result should have hdi_prob attr"
    )
    assert result.result.hdi_prob == 0.94, "Default hdi_prob should be 0.94"

    summary = result.effect_summary()
    assert "95% HDI" in summary.text, (
        f"Default effect_summary should report '95% HDI' but got: {summary.text}"
    )
    assert "94% HDI" not in summary.text
    assert result.result.hdi_prob == 0.94


def _average_identified_post_bounds(frame: pd.DataFrame) -> tuple[float, float]:
    post = frame[frame["event_time"] >= 0]
    if "identified" in post.columns:
        post = post[post["identified"]]
    return float(post["att_lower"].mean()), float(post["att_upper"].mean())


def _identified_post_event_draws(result, y_pred) -> np.ndarray:
    """Draw-wise unweighted mean of identified post-treatment event-time ATTs."""
    mu = y_pred.isel(treated_units=0)
    tau = result._observed_outcome.to_numpy() - mu.values
    treated_mask = ~result.data["_is_untreated"].to_numpy()
    treated = result.data.loc[treated_mask]
    event_time = np.asarray(treated["event_time"].values)
    treated_tau = tau[:, :, np.where(treated_mask)[0]]
    draws = []
    for event in sorted(np.unique(event_time[~np.isnan(event_time)])):
        if not result._is_event_time_att_identified(int(event)):
            continue
        mask = event_time == event
        if mask.sum() == 0:
            continue
        draws.append(treated_tau[:, :, np.where(mask)[0]].mean(axis=2))
    return np.mean(np.stack(draws, axis=0), axis=0)


@pytest.mark.integration
def test_staggered_effect_summary_recomputes_hdi_from_alpha(mock_pymc_sample):
    """effect_summary(alpha) recomputes an HDI at 1 - alpha from draws.

    Reprinting the stored 94% aggregation bounds, or averaging per-event HDI
    endpoints, fails this check. The prose interval is the HDI of the same
    average the sentence reports. A wider alpha must name a wider interval.
    """
    df = generate_staggered_did_data(
        n_units=3,
        n_time_periods=6,
        treatment_cohorts={3: 1, 4: 1},
        seed=1,
    )
    sample_kwargs_light = {
        "draws": 20,
        "tune": 20,
        "chains": 1,
        "cores": 1,
        "progressbar": False,
        "compute_convergence_checks": False,
        "random_seed": 1,
    }
    result = cp.StaggeredDifferenceInDifferences(
        df,
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treated_variable_name="treated",
        model=cp.pymc_models.LinearRegression(sample_kwargs=sample_kwargs_light),
    ).fit()

    stored_lower, stored_upper = _average_identified_post_bounds(
        result.result.att_event_time
    )
    # Replace the mock draws with a skewed posterior large enough that a 95%
    # HDI is strictly inside a 99% HDI. The bundle is frozen.
    old = result.result.y_pred
    n_draws = 400
    shape = tuple(n_draws if dim == "draw" else old.sizes[dim] for dim in old.dims)
    coords = {dim: old.coords[dim] for dim in old.dims if dim != "draw"}
    coords["draw"] = np.arange(n_draws)
    synthetic = xr.DataArray(
        np.random.default_rng(0).exponential(size=shape),
        dims=old.dims,
        coords=coords,
    )
    object.__setattr__(result.result, "y_pred", synthetic)

    summary_95 = result.effect_summary(alpha=0.05)
    summary_99 = result.effect_summary(alpha=0.01)
    summary_975 = result.effect_summary(alpha=0.025)

    assert "95% HDI" in summary_95.text
    assert "99% HDI" in summary_99.text
    assert "97.5% HDI" in summary_975.text
    assert "average 95% HDI" not in summary_95.text
    assert result.result.hdi_prob == 0.94

    from causalpy._arviz_compat import hdi_bounds

    def _oracle(prob: float) -> pd.DataFrame:
        mu = synthetic.isel(treated_units=0)
        tau = result._observed_outcome.to_numpy() - mu.values
        rows = []
        treated = result.data.loc[~result.data["_is_untreated"]]
        event_time = np.asarray(treated["event_time"].values)
        treated_tau = tau[:, :, np.where(~result.data["_is_untreated"].to_numpy())[0]]
        for event in sorted(np.unique(event_time[~np.isnan(event_time)])):
            mask = event_time == event
            tau_e = treated_tau[:, :, np.where(mask)[0]].mean(axis=2)
            lower, upper = hdi_bounds(tau_e, prob=prob, flatten_chains_draws=True)
            rows.append(
                {
                    "event_time": int(event),
                    "att_lower": lower,
                    "att_upper": upper,
                }
            )
        frame = pd.DataFrame(rows)
        frame = frame[frame["event_time"] >= 0]
        return frame

    oracle_95 = _oracle(0.95)
    oracle_99 = _oracle(0.99)
    got_95 = summary_95.table.loc[
        summary_95.table["event_time"] >= 0, ["event_time", "att_lower", "att_upper"]
    ]
    got_99 = summary_99.table.loc[
        summary_99.table["event_time"] >= 0, ["event_time", "att_lower", "att_upper"]
    ]
    # Non-identified cells are masked to NaN in the summary; compare identified rows.
    if "identified" in summary_95.table.columns:
        identified = summary_95.table.loc[
            summary_95.table["event_time"] >= 0, "identified"
        ].to_numpy()
        got_95 = got_95.loc[identified]
        got_99 = got_99.loc[identified]
        oracle_95 = oracle_95[oracle_95["event_time"].isin(got_95["event_time"])]
        oracle_99 = oracle_99[oracle_99["event_time"].isin(got_99["event_time"])]
    pd.testing.assert_frame_equal(
        got_95.reset_index(drop=True),
        oracle_95.reset_index(drop=True),
        check_exact=False,
        rtol=1e-12,
    )
    pd.testing.assert_frame_equal(
        got_99.reset_index(drop=True),
        oracle_99.reset_index(drop=True),
        check_exact=False,
        rtol=1e-12,
    )
    avg_draws = _identified_post_event_draws(result, synthetic)
    lower_95, upper_95 = hdi_bounds(avg_draws, prob=0.95, flatten_chains_draws=True)
    lower_99, upper_99 = hdi_bounds(avg_draws, prob=0.99, flatten_chains_draws=True)
    mean_lower, mean_upper = _average_identified_post_bounds(summary_95.table)
    assert (upper_95 - lower_95) < (upper_99 - lower_99)
    assert not np.isclose(lower_95, mean_lower) or not np.isclose(upper_95, mean_upper)
    assert not np.isclose(lower_95, stored_lower) or not np.isclose(
        upper_95, stored_upper
    )
    assert f"[{lower_95:.2f}, {upper_95:.2f}]" in summary_95.text
    assert f"[{lower_99:.2f}, {upper_99:.2f}]" in summary_99.text
    assert f"[{mean_lower:.2f}, {mean_upper:.2f}]" not in summary_95.text
    assert f"[{stored_lower:.2f}, {stored_upper:.2f}]" not in summary_95.text
    assert f"{float(np.mean(avg_draws)):.2f}" in summary_95.text


@pytest.mark.integration
def test_staggered_effect_summary_window_and_identification(mock_pymc_sample):
    """Summary intervals follow the event window and skip non-identified times."""
    df = generate_staggered_did_data(
        n_units=3,
        n_time_periods=6,
        treatment_cohorts={3: 1, 4: 1},
        seed=1,
    )
    sample_kwargs_light = {
        "draws": 20,
        "tune": 20,
        "chains": 1,
        "cores": 1,
        "progressbar": False,
        "compute_convergence_checks": False,
        "random_seed": 1,
    }
    result = cp.StaggeredDifferenceInDifferences(
        df,
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treated_variable_name="treated",
        event_window=(-1, 2),
        model=cp.pymc_models.LinearRegression(sample_kwargs=sample_kwargs_light),
    ).fit()
    observed_times = result.data["event_time"].dropna()
    assert ((observed_times < -1) | (observed_times > 2)).any()

    old = result.result.y_pred
    n_draws = 400
    shape = tuple(n_draws if dim == "draw" else old.sizes[dim] for dim in old.dims)
    coords = {dim: old.coords[dim] for dim in old.dims if dim != "draw"}
    coords["draw"] = np.arange(n_draws)
    synthetic = xr.DataArray(
        np.random.default_rng(0).exponential(size=shape),
        dims=old.dims,
        coords=coords,
    )
    object.__setattr__(result.result, "y_pred", synthetic)

    summary = result.effect_summary(alpha=0.05)
    assert summary.table["event_time"].between(-1, 2).all()
    assert "95% HDI" in summary.text

    post_at_zero = result.data.loc[
        (~result.data["_is_untreated"]) & (result.data["event_time"] == 0)
    ]
    assert len(post_at_zero) > 0
    result.non_identified_periods_.add(post_at_zero[result.time_variable_name].iloc[0])
    assert not result._is_event_time_att_identified(0)

    from causalpy._arviz_compat import hdi_bounds

    def _windowed_average(*, identified_only: bool) -> np.ndarray:
        mu = synthetic.isel(treated_units=0)
        tau = result._observed_outcome.to_numpy() - mu.values
        treated_mask = ~result.data["_is_untreated"].to_numpy()
        treated = result.data.loc[treated_mask]
        event_time = np.asarray(treated["event_time"].values)
        treated_tau = tau[:, :, np.where(treated_mask)[0]]
        draws = []
        low, high = result.event_window
        for event in sorted(np.unique(event_time[~np.isnan(event_time)])):
            if event < 0 or event < low or event > high:
                continue
            if identified_only and not result._is_event_time_att_identified(int(event)):
                continue
            mask = event_time == event
            draws.append(treated_tau[:, :, np.where(mask)[0]].mean(axis=2))
        return np.mean(np.stack(draws, axis=0), axis=0)

    skipped = result.effect_summary(alpha=0.05)
    unidentified = skipped.table.loc[skipped.table["event_time"] == 0]
    assert len(unidentified) == 1
    assert not bool(unidentified["identified"].iloc[0])
    assert unidentified["att"].isna().all()
    kept = _windowed_average(identified_only=True)
    included = _windowed_average(identified_only=False)
    lower, upper = hdi_bounds(kept, prob=0.95, flatten_chains_draws=True)
    wide_lower, wide_upper = hdi_bounds(included, prob=0.95, flatten_chains_draws=True)
    assert f"[{lower:.2f}, {upper:.2f}]" in skipped.text
    assert not np.isclose(lower, wide_lower) or not np.isclose(upper, wide_upper)

    result.event_window = (50, 60)
    assert result._identified_post_treatment_att_draws(result.result) is None
    empty = result.effect_summary(alpha=0.05)
    assert "HDI" not in empty.text
    assert empty.table.empty or empty.table["event_time"].between(50, 60).all()


@pytest.mark.integration
@pytest.mark.parametrize("empty_window", [(50, 60), (3, 3)])
def test_staggered_effect_summary_empty_window_at_fit(
    mock_pymc_sample, empty_window, capsys
):
    """A window that matches nothing at fit still has summary columns.

    Setting a window that contains event times afterward recomputes those
    times at ``1 - alpha``. It must not keep serving the empty stored frame.
    """
    df = generate_staggered_did_data(
        n_units=3,
        n_time_periods=6,
        treatment_cohorts={3: 1, 4: 1},
        seed=1,
    )
    sample_kwargs_light = {
        "draws": 20,
        "tune": 20,
        "chains": 1,
        "cores": 1,
        "progressbar": False,
        "compute_convergence_checks": False,
        "random_seed": 1,
    }
    result = cp.StaggeredDifferenceInDifferences(
        df,
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treated_variable_name="treated",
        event_window=empty_window,
        model=cp.pymc_models.LinearRegression(sample_kwargs=sample_kwargs_light),
    ).fit()
    observed = result.data["event_time"].dropna()
    assert observed.between(-4, 2).all()
    assert not observed.between(*empty_window).any()

    required = {"event_time", "att", "att_lower", "att_upper", "identified"}
    stored = result.result.att_event_time
    assert stored.empty
    assert required.issubset(stored.columns)

    assert result.att_event_time_draws().sizes["event_time"] == 0
    with pytest.raises(cp.DataException, match="No identified post-treatment"):
        result.att_overall_draws()
    empty = result.effect_summary(alpha=0.05)
    assert empty.table.empty
    assert required.issubset(empty.table.columns)
    assert "HDI" not in empty.text
    result.summary()
    assert "event_time" in capsys.readouterr().out

    old = result.result.y_pred
    n_draws = 400
    shape = tuple(n_draws if dim == "draw" else old.sizes[dim] for dim in old.dims)
    coords = {dim: old.coords[dim] for dim in old.dims if dim != "draw"}
    coords["draw"] = np.arange(n_draws)
    synthetic = xr.DataArray(
        np.random.default_rng(0).exponential(size=shape),
        dims=old.dims,
        coords=coords,
    )
    object.__setattr__(result.result, "y_pred", synthetic)
    result.event_window = (-1, 2)

    from causalpy._arviz_compat import hdi_bounds

    average = result._identified_post_treatment_att_draws(result.result)
    assert average is not None
    lower, upper = hdi_bounds(average, prob=0.95, flatten_chains_draws=True)
    wide_lower, wide_upper = hdi_bounds(average, prob=0.99, flatten_chains_draws=True)
    summary = result.effect_summary(alpha=0.05)
    summary_99 = result.effect_summary(alpha=0.01)
    identified = summary.table.loc[summary.table["identified"]]
    draws = result.att_event_time_draws()
    np.testing.assert_array_equal(draws.event_time, identified.event_time)
    np.testing.assert_allclose(draws.mean(("chain", "draw")), identified.att)
    np.testing.assert_allclose(result.att_overall_draws(), average)
    assert not summary.table.empty
    assert summary.table["event_time"].between(-1, 2).all()
    assert required.issubset(summary.table.columns)
    assert f"95% HDI [{lower:.2f}, {upper:.2f}]" in summary.text
    assert f"99% HDI [{wide_lower:.2f}, {wide_upper:.2f}]" in summary_99.text
    assert (wide_upper - wide_lower) > (upper - lower)
    assert result.result.att_event_time.empty
    result.summary()
    assert "event_time" in capsys.readouterr().out


# ==============================================================================
# Synthetic Data Generator Tests
# ==============================================================================


def test_generate_staggered_did_data():
    """Test the synthetic data generator."""
    df = generate_staggered_did_data(
        n_units=50,
        n_time_periods=20,
        treatment_cohorts={5: 10, 10: 10, 15: 10},
        seed=42,
    )

    assert isinstance(df, pd.DataFrame)

    # Check required columns
    required_cols = ["unit", "time", "treated", "treatment_time", "y", "y0", "tau"]
    for col in required_cols:
        assert col in df.columns, f"Missing column: {col}"

    # Check dimensions
    assert len(df) == 50 * 20  # n_units * n_time_periods

    # Check treatment cohorts
    assert df["treatment_time"].nunique() == 4  # 3 cohorts + never-treated (inf)

    # Check absorbing treatment
    for unit in df["unit"].unique():
        unit_data = df[df["unit"] == unit].sort_values("time")
        treated = unit_data["treated"].values
        # Once treated, should stay treated
        first_treated = np.where(treated == 1)[0]
        if len(first_treated) > 0:
            assert all(treated[first_treated[0] :] == 1)


def test_generate_staggered_did_data_too_many_units():
    """Test that too many units in cohorts raises ValueError."""
    with pytest.raises(ValueError, match="exceeds n_units"):
        generate_staggered_did_data(
            n_units=10,
            treatment_cohorts={5: 20},  # More than n_units
        )


def test_generate_staggered_did_data_fills_effects_forward():
    """Missing event-times keep the latest mapped effect already in the past."""
    quiet = {"unit_fe_scale": 0.0, "time_fe_scale": 0.0, "sigma": 0.0, "seed": 0}

    gap = generate_staggered_did_data(
        n_units=1,
        n_time_periods=8,
        treatment_cohorts={0: 1},
        treatment_effects={0: 1.0, 5: 0.0},
        **quiet,
    )
    assert gap["tau"].tolist() == [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]
    assert (gap["y"] - gap["y0"]).tolist() == gap["tau"].tolist()

    delayed = generate_staggered_did_data(
        n_units=1,
        n_time_periods=5,
        treatment_cohorts={0: 1},
        treatment_effects={3: 4.0},
        **quiet,
    )
    assert delayed["tau"].tolist() == [0.0, 0.0, 0.0, 4.0, 4.0]

    stepped = generate_staggered_did_data(
        n_units=1,
        n_time_periods=7,
        treatment_cohorts={0: 1},
        treatment_effects={0: 1.0, 2: 3.0, 5: 0.0},
        **quiet,
    )
    assert stepped["tau"].tolist() == [1.0, 1.0, 3.0, 3.0, 3.0, 0.0, 0.0]

    never = generate_staggered_did_data(
        n_units=1,
        n_time_periods=4,
        treatment_cohorts={},
        treatment_effects={3: 4.0},
        **quiet,
    )
    assert never["tau"].tolist() == [0.0, 0.0, 0.0, 0.0]


# ==============================================================================
# Additional Coverage Tests
# ==============================================================================


def test_staggered_did_explicit_treatment_time_column():
    """Test using treatment_time_variable_name explicitly provided."""
    df = pd.DataFrame(
        {
            "unit": [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2],
            "time": [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3],
            "treated": [0, 0, 1, 1, 0, 1, 1, 1, 0, 0, 0, 0],
            "treatment_time": [2, 2, 2, 2, 1, 1, 1, 1, np.inf, np.inf, np.inf, np.inf],
            "y": [1, 2, 5, 6, 1, 4, 5, 6, 1, 2, 2, 3],
        }
    )

    result = cp.StaggeredDifferenceInDifferences(
        df,
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treatment_time_variable_name="treatment_time",
        model=LinearRegression(),
    )

    # Check treatment times are correctly read from column
    assert result.data.loc[result.data["unit"] == 0, "G"].iloc[0] == 2
    assert result.data.loc[result.data["unit"] == 1, "G"].iloc[0] == 1
    assert result.data.loc[result.data["unit"] == 2, "G"].iloc[0] == np.inf


def test_staggered_did_missing_treatment_time_column():
    """Test that missing treatment_time column raises DataException."""
    df = pd.DataFrame(
        {
            "unit": [0, 0, 0, 1, 1, 1],
            "time": [0, 1, 2, 0, 1, 2],
            "treated": [0, 0, 1, 0, 0, 0],
            "y": [1, 2, 3, 1, 2, 2],
        }
    )

    with pytest.raises(cp.custom_exceptions.DataException, match="treatment_time"):
        cp.StaggeredDifferenceInDifferences(
            df,
            formula="y ~ 1 + C(unit) + C(time)",
            unit_variable_name="unit",
            time_variable_name="time",
            treatment_time_variable_name="nonexistent_treatment_time",
            model=LinearRegression(),
        )


def test_staggered_did_group_time_att_structure():
    """Test that group-time ATT table has correct structure."""
    df = generate_staggered_did_data(
        n_units=30,
        n_time_periods=15,
        treatment_cohorts={5: 10, 10: 10},
        seed=42,
    )

    result = cp.StaggeredDifferenceInDifferences(
        df,
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treated_variable_name="treated",
        model=LinearRegression(),
    ).fit()

    # Check group-time ATT table structure
    assert isinstance(result.result.att_group_time, pd.DataFrame)
    assert "cohort" in result.result.att_group_time.columns
    assert "time" in result.result.att_group_time.columns
    assert "att" in result.result.att_group_time.columns

    # Check we have multiple cohorts
    assert len(result.result.att_group_time["cohort"].unique()) >= 2


def _no_never_treated_staggered_did_df() -> pd.DataFrame:
    """Return a staggered panel where every unit is eventually treated."""
    return generate_staggered_did_data(
        n_units=20,
        n_time_periods=10,
        treatment_cohorts={3: 10, 7: 10},
        seed=42,
    )


@pytest.mark.parametrize(
    "model_factory",
    [
        pytest.param(lambda: LinearRegression(), id="ols"),
        pytest.param(
            lambda: cp.pymc_models.LinearRegression(sample_kwargs=sample_kwargs),
            id="pymc",
        ),
    ],
)
def test_staggered_did_warns_non_identified_without_never_treated(
    model_factory, mock_pymc_sample
):
    """No never-treated units should warn about non-identified post-treatment ATTs."""
    df = _no_never_treated_staggered_did_df()

    with pytest.warns(
        UserWarning, match="No untreated observations in calendar period"
    ):
        result = cp.StaggeredDifferenceInDifferences(
            df,
            formula="y ~ 1 + C(unit) + C(time)",
            unit_variable_name="unit",
            time_variable_name="time",
            treated_variable_name="treated",
            treatment_time_variable_name="treatment_time",
            model=model_factory(),
        ).fit()

    assert result.non_identified_periods_
    assert 7 in result.non_identified_periods_
    assert 7 in result.non_identified_cohorts_

    assert "identified" in result.result.att_group_time.columns
    non_identified_gt = result.result.att_group_time[
        ~result.result.att_group_time["identified"]
    ]
    assert len(non_identified_gt) > 0
    assert non_identified_gt["att"].isna().all()

    assert "identified" in result.result.att_event_time.columns
    non_identified_et = result.result.att_event_time[
        (result.result.att_event_time["event_time"] >= 0)
        & ~result.result.att_event_time["identified"]
    ]
    assert len(non_identified_et) > 0
    assert non_identified_et["att"].isna().all()


def test_staggered_did_get_plot_data_bayesian_masks_non_identified_on_recompute(
    mock_pymc_sample,
):
    """Non-default hdi_prob recompute path must still mask non-identified cells."""
    df = _no_never_treated_staggered_did_df()

    with pytest.warns(
        UserWarning, match="No untreated observations in calendar period"
    ):
        result = cp.StaggeredDifferenceInDifferences(
            df,
            formula="y ~ 1 + C(unit) + C(time)",
            unit_variable_name="unit",
            time_variable_name="time",
            treated_variable_name="treated",
            treatment_time_variable_name="treatment_time",
            model=cp.pymc_models.LinearRegression(sample_kwargs=sample_kwargs),
        ).fit()

    plot_data = result.get_plot_data(hdi_prob=0.80)

    assert "identified" in plot_data.columns
    non_identified_post = plot_data[
        (plot_data["event_time"] >= 0) & ~plot_data["identified"]
    ]
    assert len(non_identified_post) > 0
    assert non_identified_post["att"].isna().all()
    assert non_identified_post["att_lower"].isna().all()
    assert non_identified_post["att_upper"].isna().all()


def test_staggered_did_effect_summary_excludes_non_identified_cells():
    """effect_summary prose should average only identified post-treatment ATTs."""
    df = _no_never_treated_staggered_did_df()

    with pytest.warns(
        UserWarning, match="No untreated observations in calendar period"
    ):
        result = cp.StaggeredDifferenceInDifferences(
            df,
            formula="y ~ 1 + C(unit) + C(time)",
            unit_variable_name="unit",
            time_variable_name="time",
            treated_variable_name="treated",
            treatment_time_variable_name="treatment_time",
            model=LinearRegression(),
        ).fit()

    post_treatment = result.result.att_event_time[
        result.result.att_event_time["event_time"] >= 0
    ]
    assert (~post_treatment["identified"]).any()

    summary = result.effect_summary()
    assert "Staggered DiD" in summary.text
    assert isinstance(summary.table, pd.DataFrame)


def _always_treated_cohort_panel() -> pd.DataFrame:
    """Unit A is treated in every period; unit C is treated from time 2."""
    rows = []
    for unit, start in (("A", 0), ("B", None), ("C", 2)):
        for time in range(4):
            treated = int(start is not None and time >= start)
            rows.append(
                {
                    "unit": unit,
                    "time": time,
                    "treated": treated,
                    "y": 10.0 * (unit == "A") + 5.0 * treated,
                }
            )
    return pd.DataFrame(rows)


def test_always_treated_cohort_is_non_identified():
    """A cohort with no untreated observation of its own unit is not identified.

    Calendar-period untreated support from other units is not enough. Cohort is
    the treatment time, not the unit label. On current main this panel wrongly
    reports cohort 0.0 as identified with ATT 15.0 and averages that cell in.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = cp.StaggeredDifferenceInDifferences(
            _always_treated_cohort_panel(),
            formula="y ~ 1 + C(unit) + C(time)",
            unit_variable_name="unit",
            time_variable_name="time",
            treated_variable_name="treated",
            model=LinearRegression(),
        ).fit()

    group_time = result.result.att_group_time
    always_treated = group_time[group_time["cohort"] == 0.0]
    later = group_time[group_time["cohort"] == 2.0]
    assert len(always_treated) == 4
    assert not always_treated["identified"].any()
    assert always_treated["att"].isna().all()
    assert 0.0 in result.non_identified_cohorts_
    assert later["identified"].all()
    assert np.allclose(later["att"], 5.0)

    event_time = result.result.att_event_time
    post = event_time[event_time["event_time"] >= 0]
    only_always = post[post["event_time"].isin([2, 3])]
    shared = post[post["event_time"].isin([0, 1])]
    assert len(only_always) == 2
    assert not only_always["identified"].any()
    assert only_always["att"].isna().all()
    assert np.issubdtype(only_always["n_obs"].dtype, np.number)
    assert list(only_always["n_obs"]) == [1, 1]
    assert shared["identified"].all()
    assert np.allclose(shared["att"], 5.0)
    assert list(shared["n_obs"]) == [1, 1]
    assert post.loc[post["identified"], "att"].mean() == 5.0
    summary = result.effect_summary().text
    assert "12.50" not in summary
    assert "5.00" in summary
    assert any(
        "no untreated observation of their own units" in str(item.message)
        for item in caught
    )
    # An event time with no contributing cohort stays identified.
    assert result._is_event_time_att_identified(10_000) is True
    # The writer must not duplicate an ineligible event time already in the frame.
    restored = result._append_missing_own_unit_event_rows(event_time)
    assert list(restored["event_time"]) == list(event_time["event_time"])
    assert len(restored) == len(event_time)


@pytest.mark.integration
def test_always_treated_cohort_bayesian_paths_skip_ineligible_event_times(
    mock_pymc_sample,
):
    """Bayesian aggregation, plots, and summaries skip always-treated cohorts.

    Event times that only the always-treated cohort contributes are omitted from
    the draw mean and restored as non-identified rows. Event times shared with a
    cohort that has its own untreated observation stay identified.
    """
    with pytest.warns(UserWarning, match="no untreated observation of their own units"):
        result = cp.StaggeredDifferenceInDifferences(
            _always_treated_cohort_panel(),
            formula="y ~ 1 + C(unit) + C(time)",
            unit_variable_name="unit",
            time_variable_name="time",
            treated_variable_name="treated",
            model=cp.pymc_models.LinearRegression(sample_kwargs=sample_kwargs),
        ).fit()

    event_time = result.result.att_event_time
    only_always = event_time[event_time["event_time"].isin([2, 3])]
    shared = event_time[event_time["event_time"].isin([0, 1])]
    assert not only_always["identified"].any()
    assert only_always["att"].isna().all()
    assert shared["identified"].all()
    assert shared["att"].notna().all()

    plot_data = result.get_plot_data(hdi_prob=0.8)
    plot_only = plot_data[plot_data["event_time"].isin([2, 3])]
    plot_shared = plot_data[plot_data["event_time"].isin([0, 1])]
    assert not plot_only["identified"].any()
    assert plot_only["att"].isna().all()
    assert plot_shared["identified"].all()
    assert np.issubdtype(plot_data["n_obs"].dtype, np.number)

    summary = result.effect_summary(alpha=0.05)
    assert "Staggered DiD" in summary.text
    assert set(summary.table.loc[summary.table["identified"], "event_time"]) >= {0, 1}
    assert not summary.table.loc[
        summary.table["event_time"].isin([2, 3]), "identified"
    ].any()


def test_cohort_with_one_own_untreated_observation_stays_identified():
    """One untreated observation of the cohort's own unit keeps that cohort identified."""
    rows = []
    for unit, start, times in (
        ("A", 0, range(0, 4)),
        ("D", 0, range(-1, 4)),
        ("B", None, range(-1, 4)),
        ("C", 2, range(-1, 4)),
    ):
        for time in times:
            treated = int(start is not None and time >= start)
            rows.append(
                {
                    "unit": unit,
                    "time": time,
                    "treated": treated,
                    "y": 10.0 * (unit == "A") + 3.0 * (unit == "D") + 5.0 * treated,
                }
            )

    result = cp.StaggeredDifferenceInDifferences(
        pd.DataFrame(rows),
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treated_variable_name="treated",
        model=LinearRegression(),
    ).fit()

    group_time = result.result.att_group_time
    cohort_0 = group_time[group_time["cohort"] == 0.0]
    cohort_2 = group_time[group_time["cohort"] == 2.0]
    assert cohort_0["identified"].all()
    assert np.allclose(cohort_0["att"], 9.625)
    assert cohort_2["identified"].all()
    assert np.allclose(cohort_2["att"], 5.0)
    assert result.result.att_event_time["identified"].all()


def test_staggered_did_mark_non_identified_att_rows_edge_cases():
    """Cover empty and unknown-column paths in _mark_non_identified_att_rows."""
    df = _no_never_treated_staggered_did_df()

    with pytest.warns(
        UserWarning, match="No untreated observations in calendar period"
    ):
        result = cp.StaggeredDifferenceInDifferences(
            df,
            formula="y ~ 1 + C(unit) + C(time)",
            unit_variable_name="unit",
            time_variable_name="time",
            treated_variable_name="treated",
            treatment_time_variable_name="treatment_time",
            model=LinearRegression(),
        )

    empty = result._mark_non_identified_att_rows(pd.DataFrame())
    assert list(empty.columns) == ["identified"]
    assert len(empty) == 0

    unknown_cols = result._mark_non_identified_att_rows(pd.DataFrame({"x": [1]}))
    assert unknown_cols["identified"].all()


@pytest.mark.parametrize(
    "model_factory",
    [
        # fit_intercept=False avoids the BaseExperiment fit_intercept
        # override warning (#664) which would be caught by the
        # simplefilter("error") below.
        pytest.param(lambda: LinearRegression(fit_intercept=False), id="ols"),
        pytest.param(
            lambda: cp.pymc_models.LinearRegression(sample_kwargs=sample_kwargs),
            id="pymc",
        ),
    ],
)
def test_staggered_did_all_identified_with_never_treated(
    model_factory, mock_pymc_sample
):
    """Never-treated units should identify all post-treatment ATT cells."""
    df = generate_staggered_did_data(
        n_units=30,
        n_time_periods=10,
        treatment_cohorts={3: 10, 7: 10},
        seed=42,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        result = cp.StaggeredDifferenceInDifferences(
            df,
            formula="y ~ 1 + C(unit) + C(time)",
            unit_variable_name="unit",
            time_variable_name="time",
            treated_variable_name="treated",
            treatment_time_variable_name="treatment_time",
            model=model_factory(),
        ).fit()

    assert result.non_identified_periods_ == set()
    assert result.result.att_group_time["identified"].all()
    post_treatment = result.result.att_event_time[
        result.result.att_event_time["event_time"] >= 0
    ]
    assert post_treatment["identified"].all()


def test_staggered_did_no_untreated_observations():
    """Test that having no untreated observations raises DataException."""
    # All units treated from time 0
    df = pd.DataFrame(
        {
            "unit": [0, 0, 0, 1, 1, 1],
            "time": [0, 1, 2, 0, 1, 2],
            "treated": [1, 1, 1, 1, 1, 1],
            "y": [1, 2, 3, 1, 2, 2],
        }
    )

    with pytest.raises(cp.custom_exceptions.DataException, match="No untreated"):
        cp.StaggeredDifferenceInDifferences(
            df,
            formula="y ~ 1 + C(unit) + C(time)",
            unit_variable_name="unit",
            time_variable_name="time",
            treated_variable_name="treated",
            model=LinearRegression(),
        )


def test_staggered_did_custom_never_treated_value():
    """Test using custom never_treated_value parameter."""
    df = pd.DataFrame(
        {
            "unit": [0, 0, 0, 0, 1, 1, 1, 1],
            "time": [0, 1, 2, 3, 0, 1, 2, 3],
            "treated": [0, 0, 1, 1, 0, 0, 0, 0],
            # Use -1 as never-treated value instead of inf
            "treatment_time": [2, 2, 2, 2, -1, -1, -1, -1],
            "y": [1, 2, 5, 6, 1, 2, 2, 3],
        }
    )

    result = cp.StaggeredDifferenceInDifferences(
        df,
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treatment_time_variable_name="treatment_time",
        never_treated_value=-1,
        model=LinearRegression(),
    )

    # Check never-treated unit is correctly identified
    assert result.data.loc[result.data["unit"] == 1, "G"].iloc[0] == -1
    # Never-treated should have NaN event_time
    assert all(pd.isna(result.data.loc[result.data["unit"] == 1, "event_time"]))


def test_staggered_did_does_not_modify_original_data():
    """Test that original data is not modified."""
    df = generate_staggered_did_data(
        n_units=20,
        n_time_periods=10,
        treatment_cohorts={5: 10},
        seed=42,
    )

    # Store original columns
    original_columns = set(df.columns)
    original_shape = df.shape

    _ = cp.StaggeredDifferenceInDifferences(
        df,
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treated_variable_name="treated",
        model=LinearRegression(),
    )

    # Original data should be unchanged
    assert set(df.columns) == original_columns
    assert df.shape == original_shape
    assert "G" not in df.columns
    assert "event_time" not in df.columns


def test_staggered_did_cohorts_attribute():
    """Test that cohorts attribute is correctly populated."""
    df = generate_staggered_did_data(
        n_units=30,
        n_time_periods=15,
        treatment_cohorts={5: 10, 10: 10, 15: 5},
        seed=42,
    )

    result = cp.StaggeredDifferenceInDifferences(
        df,
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treated_variable_name="treated",
        model=LinearRegression(),
    )

    # Check cohorts attribute
    assert hasattr(result, "cohorts")
    assert isinstance(result.cohorts, list)
    # Should have 3 cohorts (not including never-treated)
    assert 5 in result.cohorts
    assert 10 in result.cohorts
    # Cohorts should be sorted
    assert result.cohorts == sorted(result.cohorts)


def test_staggered_did_labels_attribute():
    """Test that labels attribute is correctly populated."""
    df = generate_staggered_did_data(
        n_units=20,
        n_time_periods=10,
        treatment_cohorts={5: 10},
        seed=42,
    )

    result = cp.StaggeredDifferenceInDifferences(
        df,
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treated_variable_name="treated",
        model=LinearRegression(),
    )

    # Check labels attribute
    assert hasattr(result, "labels")
    assert isinstance(result.labels, list)
    assert len(result.labels) > 0
    # Should include intercept
    assert "Intercept" in result.labels


def test_staggered_did_ols_att_std_column():
    """Test that OLS ATT table includes standard deviation column."""
    df = generate_staggered_did_data(
        n_units=30,
        n_time_periods=15,
        treatment_cohorts={5: 15},
        seed=42,
    )

    result = cp.StaggeredDifferenceInDifferences(
        df,
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treated_variable_name="treated",
        model=LinearRegression(),
    ).fit()

    # Check OLS-specific columns
    assert "att_std" in result.result.att_event_time.columns
    assert "n_obs" in result.result.att_event_time.columns


def test_staggered_did_dynamic_effects_recovery():
    """Test recovery of dynamic (time-varying) treatment effects."""
    # Generate data with dynamic effects that increase over time
    dynamic_effects = {0: 1.0, 1: 2.0, 2: 3.0, 3: 4.0, 4: 5.0}

    df = generate_staggered_did_data(
        n_units=50,
        n_time_periods=20,
        treatment_cohorts={5: 20, 10: 20},
        treatment_effects=dynamic_effects,
        sigma=0.1,  # Low noise
        seed=42,
    )

    result = cp.StaggeredDifferenceInDifferences(
        df,
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treated_variable_name="treated",
        model=LinearRegression(),
    ).fit()

    # Check that effects are increasing (qualitatively correct pattern)
    att_et = result.result.att_event_time
    post_treatment = att_et[att_et["event_time"] >= 0].sort_values("event_time")

    if len(post_treatment) >= 3:
        # Later event-times should have higher effects on average
        early_effect = post_treatment.iloc[0]["att"]
        late_effect = post_treatment.iloc[-1]["att"]
        assert late_effect > early_effect, (
            "Dynamic effects should show increasing pattern"
        )


def test_staggered_did_plot_elements_ols():
    """Test that OLS plot contains expected elements."""
    df = generate_staggered_did_data(
        n_units=30,
        n_time_periods=15,
        treatment_cohorts={5: 15},
        seed=42,
    )

    result = cp.StaggeredDifferenceInDifferences(
        df,
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treated_variable_name="treated",
        model=LinearRegression(),
    ).fit()

    fig, axes = result.plot()

    # Check plot structure
    assert len(axes) == 1
    ax = axes[0]

    # Check axis labels
    assert "Event Time" in ax.get_xlabel()
    assert "Effect Estimate" in ax.get_ylabel()

    # Check title
    assert "Staggered DiD" in ax.get_title()

    # Check legend exists
    assert ax.get_legend() is not None

    plt.close(fig)


def test_staggered_did_plot_group_time_elements_ols():
    """Test that OLS group-time plot contains expected cohort trajectories."""
    df = generate_staggered_did_data(
        n_units=30,
        n_time_periods=15,
        treatment_cohorts={5: 10, 10: 10},
        seed=42,
    )

    result = cp.StaggeredDifferenceInDifferences(
        df,
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treated_variable_name="treated",
        model=LinearRegression(),
    ).fit()

    fig, axes = result.plot_group_time(show=False)

    assert len(axes) == len(result.cohorts)
    assert axes[0].get_shared_y_axes().joined(axes[0], axes[1])
    assert axes[0].get_xlabel() == ""
    assert "Event Time" in axes[-1].get_xlabel()
    for ax, cohort in zip(axes, result.cohorts, strict=True):
        assert "ATT(g, e)" in ax.get_ylabel()
        assert "placebo" in ax.get_ylabel()
        assert f"Cohort {cohort}" in ax.get_title()
        legend = ax.get_legend()
        assert legend is not None
        legend_labels = {text.get_text() for text in legend.get_texts()}
        assert {"Placebo estimate", "ATT estimate"}.issubset(legend_labels)

    plt.close(fig)


def test_staggered_did_plot_group_time_overlay_calendar_ols():
    """Test that OLS group-time plot can overlay cohorts on calendar time."""
    df = generate_staggered_did_data(
        n_units=30,
        n_time_periods=15,
        treatment_cohorts={5: 10, 10: 10},
        seed=42,
    )

    result = cp.StaggeredDifferenceInDifferences(
        df,
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treated_variable_name="treated",
        model=LinearRegression(),
    ).fit()

    fig, axes = result.plot_group_time(
        layout="overlay", x_axis="calendar_time", show=False
    )

    assert len(axes) == 1
    ax = axes[0]
    assert "Calendar Time" in ax.get_xlabel()
    assert "ATT(g, t)" in ax.get_ylabel()
    assert "Cohort Trajectories" in ax.get_title()

    legend = ax.get_legend()
    assert legend is not None
    legend_labels = {text.get_text() for text in legend.get_texts()}
    expected_labels = {
        label
        for cohort in result.cohorts
        for label in (f"Cohort {cohort} placebo", f"Cohort {cohort} ATT")
    }
    assert expected_labels.issubset(legend_labels)

    plt.close(fig)


@pytest.mark.integration
def test_staggered_did_plot_elements_bayesian(mock_pymc_sample):
    """Test that Bayesian plot contains expected elements."""
    df = generate_staggered_did_data(
        n_units=30,
        n_time_periods=15,
        treatment_cohorts={5: 15},
        seed=42,
    )

    result = cp.StaggeredDifferenceInDifferences(
        df,
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treated_variable_name="treated",
        model=cp.pymc_models.LinearRegression(sample_kwargs=sample_kwargs),
    ).fit()

    fig, axes = result.plot()

    # Check plot structure
    assert len(axes) == 1
    ax = axes[0]

    # Check axis labels
    assert "Event Time" in ax.get_xlabel()
    assert "Effect Estimate" in ax.get_ylabel()

    plt.close(fig)


@pytest.mark.integration
def test_staggered_did_plot_group_time_elements_bayesian(mock_pymc_sample):
    """Test that Bayesian group-time plot contains expected cohort trajectories."""
    df = generate_staggered_did_data(
        n_units=30,
        n_time_periods=15,
        treatment_cohorts={5: 10, 10: 10},
        seed=42,
    )

    result = cp.StaggeredDifferenceInDifferences(
        df,
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treated_variable_name="treated",
        model=cp.pymc_models.LinearRegression(sample_kwargs=sample_kwargs),
    ).fit()

    fig, axes = result.plot_group_time(show=False)

    assert len(axes) == len(result.cohorts)
    assert axes[0].get_shared_y_axes().joined(axes[0], axes[1])
    assert axes[0].get_xlabel() == ""
    assert "Event Time" in axes[-1].get_xlabel()
    for ax, cohort in zip(axes, result.cohorts, strict=True):
        assert "ATT(g, e)" in ax.get_ylabel()
        assert "placebo" in ax.get_ylabel()
        assert f"Cohort {cohort}" in ax.get_title()
        legend = ax.get_legend()
        assert legend is not None
        legend_labels = {text.get_text() for text in legend.get_texts()}
        assert {"Placebo estimate", "ATT estimate"}.issubset(legend_labels)

    plt.close(fig)


def test_staggered_did_summary_can_include_group_time(capsys):
    """Test that summary can print the group-time ATT table on request."""
    df = generate_staggered_did_data(
        n_units=30,
        n_time_periods=15,
        treatment_cohorts={5: 10, 10: 10},
        seed=42,
    )

    result = cp.StaggeredDifferenceInDifferences(
        df,
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treated_variable_name="treated",
        model=LinearRegression(),
    ).fit()

    result.summary(include_group_time=True)
    captured = capsys.readouterr().out

    assert "Event-time estimates:" in captured
    assert "Group-time estimates:" in captured
    assert "cohort" in captured
    assert "time" in captured


def test_staggered_did_n_obs_column():
    """Test that n_obs column correctly counts treated observations per event-time."""
    # Create small controlled dataset
    df = pd.DataFrame(
        {
            "unit": [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3],
            "time": [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3],
            # Units 0 and 1 treated at time 2, units 2 and 3 never treated
            "treated": [0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
            "treatment_time": [
                2,
                2,
                2,
                2,
                2,
                2,
                2,
                2,
                np.inf,
                np.inf,
                np.inf,
                np.inf,
                np.inf,
                np.inf,
                np.inf,
                np.inf,
            ],
            "y": [1, 2, 5, 6, 1, 2, 5, 6, 1, 2, 2, 3, 1, 2, 2, 3],
        }
    )

    result = cp.StaggeredDifferenceInDifferences(
        df,
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treatment_time_variable_name="treatment_time",
        model=LinearRegression(),
    ).fit()

    # Check n_obs for each event time
    # event_time 0: 2 units (0 and 1) at time 2
    # event_time 1: 2 units (0 and 1) at time 3
    att_et = result.result.att_event_time
    e0_obs = att_et.loc[att_et["event_time"] == 0, "n_obs"].values[0]
    e1_obs = att_et.loc[att_et["event_time"] == 1, "n_obs"].values[0]

    assert e0_obs == 2, f"Expected 2 observations at event_time 0, got {e0_obs}"
    assert e1_obs == 2, f"Expected 2 observations at event_time 1, got {e1_obs}"


@pytest.mark.integration
def test_staggered_did_bayesian_uncertainty_reasonable(mock_pymc_sample):
    """Test that Bayesian uncertainty intervals are reasonable."""
    df = generate_staggered_did_data(
        n_units=30,
        n_time_periods=15,
        treatment_cohorts={5: 15},
        seed=42,
    )

    result = cp.StaggeredDifferenceInDifferences(
        df,
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treated_variable_name="treated",
        model=cp.pymc_models.LinearRegression(sample_kwargs=sample_kwargs),
    ).fit()

    att_et = result.result.att_event_time

    # Check that all rows have uncertainty bounds
    assert all(att_et["att_lower"].notna())
    assert all(att_et["att_upper"].notna())

    # Lower bound should be less than upper bound
    assert all(att_et["att_lower"] <= att_et["att_upper"])

    # Point estimate should be within bounds
    assert all(att_et["att"] >= att_et["att_lower"])
    assert all(att_et["att"] <= att_et["att_upper"])


def test_staggered_did_reference_event_time_param():
    """Test that reference_event_time parameter is stored correctly."""
    df = generate_staggered_did_data(
        n_units=30,
        n_time_periods=15,
        treatment_cohorts={5: 15},
        seed=42,
    )

    result = cp.StaggeredDifferenceInDifferences(
        df,
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treated_variable_name="treated",
        reference_event_time=-2,
        model=LinearRegression(),
    )

    assert result.reference_event_time == -2


def test_staggered_did_expt_type():
    """Test that experiment type is correctly set."""
    df = generate_staggered_did_data(
        n_units=20,
        n_time_periods=10,
        treatment_cohorts={5: 10},
        seed=42,
    )

    result = cp.StaggeredDifferenceInDifferences(
        df,
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treated_variable_name="treated",
        model=LinearRegression(),
    )

    assert result.expt_type == "Staggered Difference in Differences"


def test_staggered_did_outcome_variable_name():
    """Test that outcome variable name is correctly extracted from formula."""
    df = generate_staggered_did_data(
        n_units=20,
        n_time_periods=10,
        treatment_cohorts={5: 10},
        seed=42,
    )

    result = cp.StaggeredDifferenceInDifferences(
        df,
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treated_variable_name="treated",
        model=LinearRegression(),
    )

    assert result.outcome_variable_name == "y"


def test_staggered_did_x_full_shape():
    """Test that design matrix has correct shape."""
    n_units = 20
    n_time = 10
    df = generate_staggered_did_data(
        n_units=n_units,
        n_time_periods=n_time,
        treatment_cohorts={5: 10},
        seed=42,
    )

    result = cp.StaggeredDifferenceInDifferences(
        df,
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treated_variable_name="treated",
        model=LinearRegression(),
    )

    # Full design matrix should have n_units * n_time rows
    assert result.X_full.shape[0] == n_units * n_time
    # Columns: intercept + (n_units - 1) unit dummies + (n_time - 1) time dummies
    expected_cols = 1 + (n_units - 1) + (n_time - 1)
    assert result.X_full.shape[1] == expected_cols


def test_staggered_did_training_data_shape():
    """Test that training data only contains untreated observations."""
    df = generate_staggered_did_data(
        n_units=30,
        n_time_periods=15,
        treatment_cohorts={5: 10, 10: 10},  # 10 never-treated
        seed=42,
    )

    result = cp.StaggeredDifferenceInDifferences(
        df,
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treated_variable_name="treated",
        model=LinearRegression(),
    )

    # Training data should be subset of full data
    assert result.X_train.shape[0] < result.X_full.shape[0]
    assert result.X_train.shape[1] == result.X_full.shape[1]

    # Number of training observations should match _is_untreated
    expected_train = result.data["_is_untreated"].sum()
    assert result.X_train.shape[0] == expected_train


@pytest.mark.integration
def test_staggered_did_get_plot_data_pymc(mock_pymc_sample):
    """Test get_plot_data returns HDI columns for models with posterior draws."""
    df = generate_staggered_did_data(
        n_units=30,
        n_time_periods=15,
        treatment_cohorts={5: 15},
        seed=42,
    )

    result = cp.StaggeredDifferenceInDifferences(
        df,
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treated_variable_name="treated",
        model=cp.pymc_models.LinearRegression(sample_kwargs=sample_kwargs),
    ).fit()

    plot_data = result.get_plot_data()

    assert isinstance(plot_data, pd.DataFrame)
    assert "event_time" in plot_data.columns
    assert "att" in plot_data.columns
    assert "att_lower" in plot_data.columns
    assert "att_upper" in plot_data.columns


@pytest.mark.integration
def test_staggered_did_get_plot_data_bayesian_hdi_prob_respected(mock_pymc_sample):
    """Test that get_plot_data respects the hdi_prob parameter.

    This verifies the fix for the bug where hdi_prob was accepted but ignored,
    always returning pre-computed 94% intervals.
    """
    df = generate_staggered_did_data(
        n_units=30,
        n_time_periods=15,
        treatment_cohorts={5: 15},
        seed=42,
    )

    result = cp.StaggeredDifferenceInDifferences(
        df,
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treated_variable_name="treated",
        model=cp.pymc_models.LinearRegression(sample_kwargs=sample_kwargs),
    ).fit()

    # Get intervals with default 94% HDI
    plot_data_94 = result.get_plot_data(hdi_prob=0.94)

    # Get intervals with narrower 80% HDI
    plot_data_80 = result.get_plot_data(hdi_prob=0.80)

    # Get intervals with wider 99% HDI
    plot_data_99 = result.get_plot_data(hdi_prob=0.99)

    # Verify structure is correct for all
    for df_plot in [plot_data_94, plot_data_80, plot_data_99]:
        assert "att_lower" in df_plot.columns
        assert "att_upper" in df_plot.columns

    # Point estimates should be the same regardless of hdi_prob
    assert np.allclose(plot_data_94["att"].values, plot_data_80["att"].values)
    assert np.allclose(plot_data_94["att"].values, plot_data_99["att"].values)

    # Narrower HDI (80%) should have smaller intervals than 94%
    # interval_width = upper - lower
    width_94 = plot_data_94["att_upper"] - plot_data_94["att_lower"]
    width_80 = plot_data_80["att_upper"] - plot_data_80["att_lower"]
    width_99 = plot_data_99["att_upper"] - plot_data_99["att_lower"]

    # 80% intervals should be narrower than 94%
    assert all(width_80 <= width_94), (
        "80% HDI intervals should be narrower than 94% HDI intervals"
    )

    # 99% intervals should be wider than 94%
    assert all(width_99 >= width_94), (
        "99% HDI intervals should be wider than 94% HDI intervals"
    )


def test_staggered_did_get_plot_data_ols():
    """Test get_plot_data returns dispersion columns for point-estimate models."""
    df = generate_staggered_did_data(
        n_units=30,
        n_time_periods=15,
        treatment_cohorts={5: 15},
        seed=42,
    )

    result = cp.StaggeredDifferenceInDifferences(
        df,
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treated_variable_name="treated",
        model=LinearRegression(),
    ).fit()

    plot_data = result.get_plot_data()

    assert isinstance(plot_data, pd.DataFrame)
    assert "event_time" in plot_data.columns
    assert "att" in plot_data.columns
    assert "att_std" in plot_data.columns


def test_staggered_did_only_never_treated_as_controls():
    """Test with only never-treated units as controls (no pre-treatment periods)."""
    # All treated units are treated from time 0
    df = pd.DataFrame(
        {
            "unit": [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3],
            "time": [0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2],
            # Units 0, 1 treated from start, units 2, 3 never treated
            "treated": [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0],
            "treatment_time": [
                0,
                0,
                0,
                0,
                0,
                0,
                np.inf,
                np.inf,
                np.inf,
                np.inf,
                np.inf,
                np.inf,
            ],
            "y": [5, 6, 7, 5, 6, 7, 1, 2, 3, 1, 2, 3],
        }
    )

    with pytest.warns(UserWarning, match="no untreated observation of their own units"):
        result = cp.StaggeredDifferenceInDifferences(
            df,
            formula="y ~ 1 + C(unit) + C(time)",
            unit_variable_name="unit",
            time_variable_name="time",
            treatment_time_variable_name="treatment_time",
            model=LinearRegression(),
        ).fit()

    # Training set should only contain never-treated observations
    training_mask = result.data["_is_untreated"]
    training_units = result.data.loc[training_mask, "unit"].unique()

    # Only units 2 and 3 should be in training set
    assert set(training_units) == {2, 3}
    event_time = result.result.att_event_time
    assert len(event_time) == 3
    assert not event_time["identified"].any()
    assert event_time["att"].isna().all()
    assert list(event_time["n_obs"]) == [2, 2, 2]
    assert np.issubdtype(event_time["n_obs"].dtype, np.number)
    assert not pd.api.types.is_object_dtype(event_time["att"])
    result.plot()
    plt.close("all")


def test_staggered_did_supports_ols_bayes_attrs():
    """Test that supports_ols and supports_bayes are correctly set."""
    assert cp.StaggeredDifferenceInDifferences.supports_ols is True
    assert cp.StaggeredDifferenceInDifferences.supports_bayes is True


def test_staggered_did_skip_absorbing_validation_when_using_treatment_time():
    """Test that absorbing treatment validation is skipped when using treatment_time_variable_name."""
    # This covers line 215 - early return in _validate_absorbing_treatment
    # when treated_variable_name is not in data columns
    df = pd.DataFrame(
        {
            "unit": [0, 0, 0, 1, 1, 1],
            "time": [0, 1, 2, 0, 1, 2],
            # No 'treated' column - only treatment_time
            "treatment_time": [2, 2, 2, np.inf, np.inf, np.inf],
            "y": [1, 2, 5, 1, 2, 3],
        }
    )

    # Should not raise even though there's no treated column
    result = cp.StaggeredDifferenceInDifferences(
        df,
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treatment_time_variable_name="treatment_time",
        model=LinearRegression(),
    )

    assert result.data.loc[result.data["unit"] == 0, "G"].iloc[0] == 2


def test_staggered_did_unrecognized_model_type_fit():
    """Test that unrecognized model type raises ValueError during fit."""

    class UnknownModel:
        """A model type that is neither PyMCModel nor RegressorMixin."""

        pass

    df = generate_staggered_did_data(
        n_units=20,
        n_time_periods=10,
        treatment_cohorts={5: 10},
        seed=42,
    )

    with pytest.raises(ValueError, match="Unsupported model type"):
        cp.StaggeredDifferenceInDifferences(
            df,
            formula="y ~ 1 + C(unit) + C(time)",
            unit_variable_name="unit",
            time_variable_name="time",
            treated_variable_name="treated",
            model=UnknownModel(),  # type: ignore[arg-type]
        )


def test_staggered_did_single_cohort():
    """Test with a single treatment cohort."""
    df = generate_staggered_did_data(
        n_units=20,
        n_time_periods=15,
        treatment_cohorts={7: 10},  # Single cohort
        seed=42,
    )

    result = cp.StaggeredDifferenceInDifferences(
        df,
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treated_variable_name="treated",
        model=LinearRegression(),
    )

    # Should have exactly one cohort
    assert len(result.cohorts) == 1
    assert result.cohorts[0] == 7


def test_staggered_did_many_cohorts():
    """Test with many treatment cohorts."""
    df = generate_staggered_did_data(
        n_units=60,
        n_time_periods=20,
        treatment_cohorts={3: 10, 6: 10, 9: 10, 12: 10, 15: 10},  # 5 cohorts
        seed=42,
    )

    result = cp.StaggeredDifferenceInDifferences(
        df,
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treated_variable_name="treated",
        model=LinearRegression(),
    )

    # Should have 5 cohorts
    assert len(result.cohorts) == 5
    assert result.cohorts == [3, 6, 9, 12, 15]


def test_staggered_did_late_treatment():
    """Test with treatment occurring late in the panel."""
    df = generate_staggered_did_data(
        n_units=30,
        n_time_periods=20,
        treatment_cohorts={18: 15},  # Treatment very late
        seed=42,
    )

    result = cp.StaggeredDifferenceInDifferences(
        df,
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treated_variable_name="treated",
        model=LinearRegression(),
    ).fit()

    # Should have few post-treatment event times
    att_et = result.result.att_event_time
    assert len(att_et[att_et["event_time"] >= 0]) <= 2  # Only event times 0 and 1


def test_staggered_did_early_treatment():
    """Test with treatment occurring early in the panel."""
    df = generate_staggered_did_data(
        n_units=30,
        n_time_periods=20,
        treatment_cohorts={2: 15},  # Treatment very early
        seed=42,
    )

    result = cp.StaggeredDifferenceInDifferences(
        df,
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treated_variable_name="treated",
        model=LinearRegression(),
    ).fit()

    # Should have many post-treatment event times
    att_et = result.result.att_event_time
    assert len(att_et[att_et["event_time"] >= 0]) >= 10


def test_staggered_did_event_window_restricts_negative():
    """Test that event_window correctly restricts pre-treatment event times."""
    df = generate_staggered_did_data(
        n_units=30,
        n_time_periods=20,
        treatment_cohorts={10: 15},
        seed=42,
    )

    result = cp.StaggeredDifferenceInDifferences(
        df,
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treated_variable_name="treated",
        event_window=(-3, 5),  # Restrict pre-treatment to -3
        model=LinearRegression(),
    ).fit()

    att_et = result.result.att_event_time
    # No event times should be less than -3
    assert all(att_et["event_time"] >= -3)
    # No event times should be greater than 5
    assert all(att_et["event_time"] <= 5)


@pytest.mark.integration
def test_staggered_did_group_time_att_bayesian(mock_pymc_sample):
    """Test group-time ATT structure for Bayesian model."""
    df = generate_staggered_did_data(
        n_units=30,
        n_time_periods=15,
        treatment_cohorts={5: 10, 10: 10},
        seed=42,
    )

    result = cp.StaggeredDifferenceInDifferences(
        df,
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treated_variable_name="treated",
        model=cp.pymc_models.LinearRegression(sample_kwargs=sample_kwargs),
    ).fit()

    # Check Bayesian group-time ATT structure
    att_gt = result.result.att_group_time
    assert isinstance(att_gt, pd.DataFrame)
    assert "cohort" in att_gt.columns
    assert "time" in att_gt.columns
    assert "att" in att_gt.columns
    assert "att_lower" in att_gt.columns
    assert "att_upper" in att_gt.columns


def test_staggered_did_plot_only_post_treatment():
    """Test plot when event_window excludes pre-treatment (no shading)."""
    df = generate_staggered_did_data(
        n_units=30,
        n_time_periods=20,
        treatment_cohorts={5: 15},
        seed=42,
    )

    result = cp.StaggeredDifferenceInDifferences(
        df,
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treated_variable_name="treated",
        event_window=(0, 10),  # Only post-treatment event times
        model=LinearRegression(),
    ).fit()

    # Plot should work even without pre-treatment period
    fig, axes = result.plot()
    assert len(axes) == 1

    # Check that all event times are >= 0
    att_et = result.result.att_event_time
    assert all(att_et["event_time"] >= 0)

    plt.close(fig)


@pytest.mark.integration
def test_staggered_did_plot_only_post_treatment_bayesian(mock_pymc_sample):
    """Test Bayesian plot when event_window excludes pre-treatment."""
    df = generate_staggered_did_data(
        n_units=30,
        n_time_periods=20,
        treatment_cohorts={5: 15},
        seed=42,
    )

    result = cp.StaggeredDifferenceInDifferences(
        df,
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treated_variable_name="treated",
        event_window=(0, 10),  # Only post-treatment event times
        model=cp.pymc_models.LinearRegression(sample_kwargs=sample_kwargs),
    ).fit()

    # Plot should work even without pre-treatment period
    fig, axes = result.plot()
    assert len(axes) == 1

    plt.close(fig)


def test_staggered_did_sklearn_model_without_fit_intercept():
    """Test with sklearn model that doesn't have fit_intercept attribute."""
    from sklearn.neighbors import KNeighborsRegressor

    df = generate_staggered_did_data(
        n_units=20,
        n_time_periods=10,
        treatment_cohorts={5: 10},
        seed=42,
    )

    # KNeighborsRegressor doesn't have fit_intercept
    result = cp.StaggeredDifferenceInDifferences(
        df,
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treated_variable_name="treated",
        model=KNeighborsRegressor(n_neighbors=3),
    ).fit()

    # Should still work
    assert hasattr(result.result, "att_event_time")
    assert len(result.result.att_event_time) > 0


def test_staggered_did_att_event_time_includes_pre_and_post_treatment():
    """Test that att_event_time includes both pre and post-treatment event times.

    This verifies the design: ATT estimates are computed for both:

    - Post-treatment periods (event_time >= 0): actual treatment effects
    - Pre-treatment periods (event_time < 0): placebo check for parallel trends
    """
    df = generate_staggered_did_data(
        n_units=30,
        n_time_periods=15,
        treatment_cohorts={10: 15},  # Late treatment = many pre-treatment periods
        seed=42,
    )

    result = cp.StaggeredDifferenceInDifferences(
        df,
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treated_variable_name="treated",
        model=LinearRegression(),
    ).fit()

    att_et = result.result.att_event_time

    # ATT table should include both pre-treatment (placebo) and post-treatment effects
    pre_treatment_et = att_et[att_et["event_time"] < 0]
    post_treatment_et = att_et[att_et["event_time"] >= 0]

    assert len(pre_treatment_et) > 0, (
        "ATT table should include pre-treatment event times for placebo check"
    )
    assert len(post_treatment_et) > 0, (
        "ATT table should include post-treatment event times"
    )

    # Pre-treatment effects should be close to zero (placebo check)
    # Since data is simulated with true treatment effect only after treatment
    avg_pre_effect = pre_treatment_et["att"].mean()
    assert abs(avg_pre_effect) < 1.0, (
        f"Pre-treatment placebo effects should be close to zero, got {avg_pre_effect}"
    )

    # Plot should work with pre-treatment shading
    fig, axes = result.plot()
    assert len(axes) == 1
    plt.close(fig)


def test_unsigned_time_does_not_turn_pre_periods_into_post_treatment_draws(
    mock_pymc_sample,
):
    data = generate_staggered_did_data(
        n_units=12, n_time_periods=8, treatment_cohorts={4: 6}, seed=1
    )
    sentinel = np.uint64(2**64 - 1)
    data["time"] = data.time.astype("uint64")
    data["treatment_time"] = np.where(
        np.isfinite(data.treatment_time), np.uint64(4), sentinel
    )
    experiment = cp.StaggeredDifferenceInDifferences(
        data,
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treatment_time_variable_name="treatment_time",
        never_treated_value=sentinel,
        model=cp.pymc_models.LinearRegression(sample_kwargs=sample_kwargs),
    ).fit()
    draws = experiment.att_event_time_draws()
    np.testing.assert_array_equal(draws.event_time, np.arange(-4, 4))
    np.testing.assert_allclose(
        experiment.att_overall_draws(),
        draws.sel(event_time=slice(0, 3)).mean("event_time"),
    )


def test_fractional_pre_period_lag_is_not_event_time_zero():
    """A lag in (-1, 0) stays pre-treatment and out of the post ATT."""
    times = np.arange(0, 2.01, 0.25)
    rows = []
    for unit, cohort in ((0, 1.0), (1, np.inf)):
        for time in times:
            treated = int(unit == 0 and time >= 1.0)
            rows.append(
                {
                    "unit": unit,
                    "time": time,
                    "treated": treated,
                    "y": 6.0 if treated else 0.0,
                    "treatment_time": cohort,
                }
            )
    result = cp.StaggeredDifferenceInDifferences(
        pd.DataFrame(rows),
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treated_variable_name="treated",
        treatment_time_variable_name="treatment_time",
        model=LinearRegression(),
    ).fit()

    table = result.result.att_event_time
    assert -0.25 in set(table["event_time"])
    assert table.loc[table["event_time"] == -0.25, "att"].iloc[0] == pytest.approx(0.0)
    post = table[table["event_time"] >= 0]
    assert (post["event_time"] < 0).sum() == 0
    assert -0.25 not in set(post["event_time"])
    assert post["att"].mean() == pytest.approx(6.0)
    assert "was 6" in result.effect_summary().text
    assert "was 3.75" not in result.effect_summary().text

    for fig, axes in (result.plot(show=False), result.plot_group_time(show=False)):
        boundary = [line for line in axes[0].get_lines() if line.get_color() == "red"]
        np.testing.assert_array_equal(boundary[0].get_xdata(), [0.0, 0.0])
        plt.close(fig)


@pytest.mark.parametrize("infer_treatment_time", [False, True])
def test_datetime_time_column_uses_period_index(infer_treatment_time):
    """Month-start timestamps become period lags, not a timedelta cast."""
    months = pd.date_range("2020-01-01", periods=6, freq="MS")
    sentinel = pd.Timestamp("2099-01-01")
    adoption = pd.Timestamp("2020-04-01")
    rows = []
    for unit, cohort in ((0, adoption), (1, sentinel)):
        for time in months:
            treated = int(unit == 0 and time >= adoption)
            rows.append(
                {
                    "unit": unit,
                    "time": time,
                    "treated": treated,
                    "y": 4.0 if treated else 1.0,
                    "treatment_time": cohort,
                }
            )
    result = cp.StaggeredDifferenceInDifferences(
        pd.DataFrame(rows),
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treated_variable_name="treated",
        **(
            {}
            if infer_treatment_time
            else {
                "treatment_time_variable_name": "treatment_time",
                "never_treated_value": sentinel,
            }
        ),
        model=LinearRegression(),
    ).fit()
    treated = result.data[result.data["unit"] == 0]
    assert treated["event_time"].tolist() == [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0]
    assert result.data.loc[result.data["unit"] == 1, "event_time"].isna().all()
    fig, axes = result.plot_group_time(show=False)
    assert axes
    plt.close(fig)
    fig, axes = result.plot_group_time(show=False, x_axis="calendar_time")
    assert axes
    plt.close(fig)


def _post_treatment_headline(result: cp.StaggeredDifferenceInDifferences) -> float:
    table = result.result.att_event_time
    post = table[table["event_time"] >= 0]
    if "identified" in post.columns:
        post = post[post["identified"]]
    return float(post["att"].mean())


def _month_start_effect_panel(second_cohort: pd.Timestamp) -> pd.DataFrame:
    months = pd.date_range("2020-03-01", periods=4, freq="MS")
    sentinel = pd.Timestamp("2099-01-01")
    cohorts = {
        0: pd.Timestamp("2020-04-01"),
        1: second_cohort,
        2: sentinel,
    }
    rows = []
    for unit, cohort in cohorts.items():
        for time in months:
            treated = int(cohort != sentinel and time >= cohort)
            if not treated:
                outcome = 0.0
            elif time == months[months >= cohort][0]:
                outcome = 10.0
            else:
                outcome = 1.0
            rows.append(
                {
                    "unit": unit,
                    "time": time,
                    "treated": treated,
                    "y": outcome,
                    "treatment_time": cohort,
                }
            )
    return pd.DataFrame(rows)


def _fit_month_panel(frame: pd.DataFrame) -> cp.StaggeredDifferenceInDifferences:
    return cp.StaggeredDifferenceInDifferences(
        frame,
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treated_variable_name="treated",
        treatment_time_variable_name="treatment_time",
        never_treated_value=pd.Timestamp("2099-01-01"),
        model=LinearRegression(),
    ).fit()


def test_off_grid_treatment_time_does_not_change_headline():
    """A non-observation timestamp must not become its own period."""
    on_grid = _fit_month_panel(_month_start_effect_panel(pd.Timestamp("2020-05-01")))
    off_grid = _fit_month_panel(_month_start_effect_panel(pd.Timestamp("2020-04-15")))
    on_headline = _post_treatment_headline(on_grid)
    off_headline = _post_treatment_headline(off_grid)
    assert on_headline == pytest.approx(4.0)
    assert off_headline == pytest.approx(on_headline)
    assert pd.Timestamp("2020-04-15") not in set(off_grid.data["time"])


@pytest.mark.parametrize("infer_treatment_time", [False, True])
def test_timedelta_time_column_uses_period_index(infer_treatment_time):
    """A timedelta time column supports estimation and both plot scales."""
    days = pd.to_timedelta([0, 1, 2], unit="D")
    sentinel = pd.Timedelta(days=99)
    adoption = pd.Timedelta(days=1)
    rows = []
    for unit, cohort in ((0, adoption), (1, sentinel)):
        for time in days:
            treated = int(unit == 0 and time >= adoption)
            rows.append(
                {
                    "unit": unit,
                    "time": time,
                    "treated": treated,
                    "y": 3.0 if treated else 0.0,
                    "treatment_time": cohort,
                }
            )
    result = cp.StaggeredDifferenceInDifferences(
        pd.DataFrame(rows),
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treated_variable_name="treated",
        **(
            {}
            if infer_treatment_time
            else {
                "treatment_time_variable_name": "treatment_time",
                "never_treated_value": sentinel,
            }
        ),
        model=LinearRegression(),
    ).fit()
    assert result.data.loc[result.data["unit"] == 0, "event_time"].tolist() == [
        -1.0,
        0.0,
        1.0,
    ]
    assert result.data.loc[result.data["unit"] == 1, "event_time"].isna().all()
    for x_axis in ("event_time", "calendar_time"):
        fig, axes = result.plot_group_time(x_axis=x_axis, show=False)
        fig.canvas.draw()
        if x_axis == "calendar_time":
            boundary = [
                line for line in axes[0].get_lines() if line.get_color() == "red"
            ]
            np.testing.assert_array_equal(boundary[0].get_xdata(), [1.0, 1.0])
        plt.close(fig)


def test_placebo_sentence_names_fractional_lag():
    """A failing pre-period lag is named as stored, not truncated with int."""
    years = [2009, 2010, 2011, 2012]
    cohorts = {0: 2010.5, 1: 2010.5, 2: 2011.5, 3: 2011.5, 4: np.inf}
    rows = []
    for unit, cohort in cohorts.items():
        for time in years:
            last_pre_year = time < cohort and time + 1 >= cohort
            rows.append(
                {
                    "unit": unit,
                    "time": time,
                    "treated": int(np.isfinite(cohort) and time >= cohort),
                    "y": 5.0 if last_pre_year else 0.0,
                    "treatment_time": cohort,
                }
            )
    result = cp.StaggeredDifferenceInDifferences(
        pd.DataFrame(rows),
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treated_variable_name="treated",
        treatment_time_variable_name="treatment_time",
        model=LinearRegression(),
    ).fit()
    text = result.effect_summary().text
    check = PreTreatmentPlaceboCheck().run(result, PipelineContext(data=result.data))
    differing = check.metadata["event_times_differing"]
    assert -0.5 in differing
    assert 0 not in differing
    assert "-0.5" in text
    assert "event times -1, 0" not in text
    assert "event times 0 " not in text


def test_treatment_time_after_last_observation_is_rejected():
    """A treatment time with no observation at or after it is not a period."""
    months = pd.date_range("2020-01-01", periods=3, freq="MS")
    late = pd.Timestamp("2021-06-01")
    sentinel = pd.Timestamp("2099-01-01")
    rows = [
        {
            "unit": unit,
            "time": time,
            "treated": 0,
            "y": 0.0,
            "treatment_time": cohort,
        }
        for unit, cohort in ((0, late), (1, sentinel))
        for time in months
    ]
    with pytest.raises(cp.custom_exceptions.DataException, match="time.*2021-06-01"):
        cp.StaggeredDifferenceInDifferences(
            pd.DataFrame(rows),
            formula="y ~ 1 + C(unit) + C(time)",
            unit_variable_name="unit",
            time_variable_name="time",
            treated_variable_name="treated",
            treatment_time_variable_name="treatment_time",
            never_treated_value=sentinel,
            model=LinearRegression(),
        )


def test_numeric_calendar_facet_marks_half_period_before_treatment():
    """An integer calendar axis still draws the boundary half a period early."""
    df = generate_staggered_did_data(
        n_units=6,
        n_time_periods=6,
        treatment_cohorts={2: 2, 4: 2},
        seed=1,
    )
    result = cp.StaggeredDifferenceInDifferences(
        df,
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treated_variable_name="treated",
        model=LinearRegression(),
    ).fit()
    fig, axes = result.plot_group_time(
        layout="facet", x_axis="calendar_time", show=False
    )
    for ax, cohort in zip(axes, result.cohorts, strict=True):
        boundaries = [
            float(line.get_xdata()[0])
            for line in ax.get_lines()
            if len(line.get_xdata())
            and np.allclose(line.get_xdata(), line.get_xdata()[0])
        ]
        assert cohort - 0.5 in boundaries
    plt.close(fig)


def test_fractional_lag_uses_observed_calendar_time_for_identification():
    """The last period has no controls even when reversing the lag rounds."""
    rows = [
        {
            "unit": unit,
            "time": time,
            "cohort": cohort,
            "y": 6.0 if time >= cohort else 0.0,
        }
        for unit, cohort in ((0, -0.6), (1, 0.1))
        for time in (-0.7, -0.6, 0.1)
    ]
    with pytest.warns(UserWarning, match="No untreated observations"):
        experiment = cp.StaggeredDifferenceInDifferences(
            pd.DataFrame(rows),
            formula="y ~ 1 + C(unit) + C(time)",
            unit_variable_name="unit",
            time_variable_name="time",
            treatment_time_variable_name="cohort",
            model=LinearRegression(fit_intercept=False),
        ).fit()

    event_time = experiment.result.att_event_time
    row = event_time.loc[event_time["event_time"] > 0].iloc[0]
    assert row["event_time"] == pytest.approx(0.7)
    assert not row["identified"]
    assert pd.isna(row["att"])


def test_named_event_time_unwraps_numpy_scalar():
    """A numpy lag becomes a Python number so prose does not keep the wrapper."""
    named = _named_event_time(np.float64(-0.5))
    assert named == -0.5
    assert type(named) is float
