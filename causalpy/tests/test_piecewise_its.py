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
Tests for PiecewiseITS experiment class and step/ramp transforms.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

import causalpy as cp
from causalpy.custom_exceptions import FormulaException
from causalpy.data.simulate_data import generate_piecewise_its_data
from causalpy.transforms import RampTransform, StepTransform

# Sample kwargs for fast PyMC sampling in tests
sample_kwargs = {"tune": 20, "draws": 20, "chains": 2, "cores": 2}


# ==============================================================================
# Unit tests for step/ramp transforms
# ==============================================================================


def test_step_transform_numeric():
    """Test step transform with numeric time."""
    transform = StepTransform()
    x = np.array([0, 10, 20, 30, 40, 50, 60, 70, 80, 90])
    threshold = 50

    # Memorize
    transform.memorize_chunk(x, threshold)
    transform.memorize_finish()

    # Transform
    result = transform.transform(x, threshold)

    expected = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    np.testing.assert_array_equal(result, expected)


def test_step_transform_datetime():
    """Test step transform with datetime time."""
    transform = StepTransform()
    x = pd.date_range("2020-01-01", periods=10, freq="D")
    threshold = "2020-01-06"

    # Memorize
    transform.memorize_chunk(x, threshold)
    transform.memorize_finish()

    # Transform
    result = transform.transform(x, threshold)

    # Days 0-4 are before threshold (2020-01-01 to 2020-01-05)
    # Days 5-9 are >= threshold (2020-01-06 to 2020-01-10)
    expected = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    np.testing.assert_array_equal(result, expected)


def test_ramp_transform_numeric():
    """Test ramp transform with numeric time."""
    transform = RampTransform()
    x = np.array([0, 10, 20, 30, 40, 50, 60, 70, 80, 90])
    threshold = 50

    # Memorize
    transform.memorize_chunk(x, threshold)
    transform.memorize_finish()

    # Transform
    result = transform.transform(x, threshold)

    expected = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 10.0, 20.0, 30.0, 40.0])
    np.testing.assert_array_equal(result, expected)


def test_ramp_transform_datetime():
    """Test ramp transform with datetime time - returns days from threshold."""
    transform = RampTransform()
    x = pd.date_range("2020-01-01", periods=10, freq="D")
    threshold = "2020-01-06"

    # Memorize
    transform.memorize_chunk(x, threshold)
    transform.memorize_finish()

    # Transform
    result = transform.transform(x, threshold)

    # Ramp in days: 0 for days before, then 0, 1, 2, 3, 4 for days at/after threshold
    expected = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0])
    np.testing.assert_array_equal(result, expected)


# ==============================================================================
# Unit tests for data generation
# ==============================================================================


def test_generate_piecewise_its_data_single_interruption():
    """Test data generation with single interruption."""
    df, params = generate_piecewise_its_data(
        N=100,
        interruption_times=[50],
        baseline_intercept=10.0,
        baseline_slope=0.1,
        level_changes=[5.0],
        slope_changes=[0.2],
        seed=42,
    )

    assert df.shape == (100, 5)
    assert list(df.columns) == ["t", "y", "y_true", "counterfactual", "effect"]
    assert params["baseline_intercept"] == 10.0
    assert params["baseline_slope"] == 0.1
    assert params["level_changes"] == [5.0]
    assert params["slope_changes"] == [0.2]
    assert params["interruption_times"] == [50]


def test_generate_piecewise_its_data_multiple_interruptions():
    """Test data generation with multiple interruptions."""
    df, params = generate_piecewise_its_data(
        N=150,
        interruption_times=[50, 100],
        level_changes=[3.0, -2.0],
        slope_changes=[0.1, -0.15],
        seed=42,
    )

    assert df.shape == (150, 5)
    assert len(params["interruption_times"]) == 2
    assert len(params["level_changes"]) == 2
    assert len(params["slope_changes"]) == 2


def test_generate_piecewise_its_data_level_only():
    """Test data generation with level change only (no slope change)."""
    df, params = generate_piecewise_its_data(
        N=100,
        interruption_times=[50],
        level_changes=[5.0],
        slope_changes=[0.0],
        seed=42,
    )

    # Effect should be constant after interruption
    effect_post = df.loc[df["t"] >= 50, "effect"]
    # All post-interruption effects should be 5.0 (level change only)
    assert np.allclose(effect_post, 5.0)


def test_generate_piecewise_its_data_slope_only():
    """Test data generation with slope change only (no level change)."""
    df, params = generate_piecewise_its_data(
        N=100,
        interruption_times=[50],
        level_changes=[0.0],
        slope_changes=[0.2],
        seed=42,
    )

    # Effect should be 0 at interruption time and grow linearly
    assert df.loc[df["t"] == 50, "effect"].values[0] == 0.0
    # At t=60, effect should be 0.2 * (60 - 50) = 2.0
    assert np.isclose(df.loc[df["t"] == 60, "effect"].values[0], 2.0)


def test_generate_piecewise_its_data_effect_consistency():
    """Test that y_true = counterfactual + effect."""
    df, _ = generate_piecewise_its_data(
        N=100,
        interruption_times=[50],
        level_changes=[5.0],
        slope_changes=[0.2],
        seed=42,
    )

    # y_true should equal counterfactual + effect
    expected = df["counterfactual"] + df["effect"]
    np.testing.assert_allclose(df["y_true"], expected)


def test_generate_piecewise_its_data_invalid_interruption_time():
    """Test that invalid interruption time raises error."""
    with pytest.raises(ValueError, match="outside valid range"):
        generate_piecewise_its_data(
            N=100,
            interruption_times=[150],  # Outside range [0, 99]
        )


def test_generate_piecewise_its_data_mismatched_lengths():
    """Test that mismatched level_changes length raises error."""
    with pytest.raises(ValueError, match="level_changes length"):
        generate_piecewise_its_data(
            N=100,
            interruption_times=[50],
            level_changes=[5.0, 3.0],  # Wrong length
        )


# ==============================================================================
# Unit tests for PiecewiseITS input validation
# ==============================================================================


def test_piecewise_its_no_step_or_ramp():
    """Test that formula without step() or ramp() raises error."""
    df, _ = generate_piecewise_its_data(N=100, seed=42)
    with pytest.raises(Exception, match="step.*ramp"):
        cp.PiecewiseITS(
            df,
            formula="y ~ 1 + t",  # No step or ramp
            model=LinearRegression(),
        )


def test_piecewise_its_parser_preserves_nested_threshold_expressions():
    """Patsy's parsed factors preserve nested parentheses and commas."""
    experiment = object.__new__(cp.PiecewiseITS)
    experiment.formula = "y ~ step(t, int(50)) + ramp(t, foo(a, b))"

    assert experiment._parse_step_ramp_terms() == [
        {"transform": "step", "variable": "t", "raw_threshold": "int(50)"},
        {"transform": "ramp", "variable": "t", "raw_threshold": "foo(a, b)"},
    ]


@pytest.mark.parametrize("factor", ["np.step(t, 50)", "mystep(t, 50)"])
def test_piecewise_its_parser_requires_bare_transform_name(factor):
    """Qualified or similarly named functions are not interruption transforms."""
    assert cp.PiecewiseITS._parse_step_ramp_factor(factor) == []


@pytest.mark.parametrize("raw_threshold", ["50'", "''50''"])
def test_piecewise_its_threshold_unwraps_only_one_matched_quote_pair(raw_threshold):
    """Stray or repeated quotes are not silently stripped into valid numbers."""
    experiment = object.__new__(cp.PiecewiseITS)
    experiment.data = pd.DataFrame({"t": np.arange(100)})
    terms = [{"transform": "step", "variable": "t", "raw_threshold": raw_threshold}]

    with pytest.raises(FormulaException, match="Invalid numeric threshold"):
        experiment._extract_and_canonicalize_interruption_times(terms, "t")


def test_piecewise_its_matched_quoted_threshold_still_parses():
    """A single matched quote pair remains supported."""
    experiment = object.__new__(cp.PiecewiseITS)
    experiment.data = pd.DataFrame({"t": np.arange(100)})
    terms = [{"transform": "step", "variable": "t", "raw_threshold": "'50'"}]

    assert experiment._extract_and_canonicalize_interruption_times(terms, "t") == [50]


def test_piecewise_its_missing_column():
    """Test that missing column in formula raises error."""
    from patsy import PatsyError

    df = pd.DataFrame({"t": range(100), "y": np.random.randn(100)})
    with pytest.raises(PatsyError):
        cp.PiecewiseITS(
            df,
            formula="y ~ 1 + t + step(t, 50) + nonexistent",
            model=LinearRegression(),
        )


def test_piecewise_its_mixed_step_variables_fail_fast():
    """Test that mixed step/ramp time variables are rejected."""
    df = pd.DataFrame(
        {
            "t": np.arange(100),
            "month": np.tile(np.arange(1, 13), 9)[:100],
            "y": np.random.randn(100),
        }
    )
    with pytest.raises(FormulaException, match="exactly one time variable"):
        cp.PiecewiseITS(
            df,
            formula="y ~ 1 + t + step(t, 50) + step(month, 6)",
            model=LinearRegression(),
        )


def test_piecewise_its_invalid_datetime_threshold_fail_fast():
    """Test invalid datetime thresholds fail during initialization."""
    dates = pd.date_range("2020-01-01", periods=100, freq="D")
    df = pd.DataFrame({"date": dates, "y": np.random.randn(100)})
    with pytest.raises(FormulaException, match="Invalid datetime threshold"):
        cp.PiecewiseITS(
            df,
            formula="y ~ 1 + step(date, 'not-a-date')",
            model=LinearRegression(),
        )


def test_piecewise_its_invalid_numeric_threshold_fail_fast():
    """Test invalid numeric thresholds fail during initialization."""
    df = pd.DataFrame({"t": np.arange(100), "y": np.random.randn(100)})
    with pytest.raises(FormulaException, match="Invalid numeric threshold"):
        cp.PiecewiseITS(
            df,
            formula="y ~ 1 + t + step(t, 'abc')",
            model=LinearRegression(),
        )


# ==============================================================================
# Integration tests with OLS model
# ==============================================================================


def test_piecewise_its_ols_single_interruption():
    """Test PiecewiseITS with OLS model and single interruption."""
    df, params = generate_piecewise_its_data(
        N=100,
        interruption_times=[50],
        level_changes=[5.0],
        slope_changes=[0.2],
        noise_sigma=0.5,
        seed=42,
    )

    result = cp.PiecewiseITS(
        df,
        formula="y ~ 1 + t + step(t, 50) + ramp(t, 50)",
        model=LinearRegression(),
    ).fit()

    assert isinstance(result, cp.PiecewiseITS)
    assert result.result.score["unit_0_r2"] > 0.9  # Should fit well with low noise
    assert len(result.labels) == 4  # Intercept, time, step, ramp


def test_piecewise_its_ols_multiple_interruptions():
    """Test PiecewiseITS with OLS model and multiple interruptions."""
    df, params = generate_piecewise_its_data(
        N=150,
        interruption_times=[50, 100],
        level_changes=[3.0, -2.0],
        slope_changes=[0.1, -0.15],
        noise_sigma=0.5,
        seed=42,
    )

    result = cp.PiecewiseITS(
        df,
        formula="y ~ 1 + t + step(t, 50) + ramp(t, 50) + step(t, 100) + ramp(t, 100)",
        model=LinearRegression(),
    )

    assert isinstance(result, cp.PiecewiseITS)
    # 6 labels: Intercept, t, step(t,50), ramp(t,50), step(t,100), ramp(t,100)
    assert len(result.labels) == 6


def test_piecewise_its_ols_level_only():
    """Test PiecewiseITS with OLS model and level change only."""
    df, _ = generate_piecewise_its_data(
        N=100,
        interruption_times=[50],
        level_changes=[5.0],
        slope_changes=[0.0],
        noise_sigma=0.5,
        seed=42,
    )

    result = cp.PiecewiseITS(
        df,
        formula="y ~ 1 + t + step(t, 50)",  # Only step, no ramp
        model=LinearRegression(),
    )

    # 3 labels: Intercept, time, step
    assert len(result.labels) == 3
    assert any("step" in label for label in result.labels)
    assert not any("ramp" in label for label in result.labels)


def test_piecewise_its_ols_slope_only():
    """Test PiecewiseITS with OLS model and slope change only."""
    df, _ = generate_piecewise_its_data(
        N=100,
        interruption_times=[50],
        level_changes=[0.0],
        slope_changes=[0.2],
        noise_sigma=0.5,
        seed=42,
    )

    result = cp.PiecewiseITS(
        df,
        formula="y ~ 1 + t + ramp(t, 50)",  # Only ramp, no step
        model=LinearRegression(),
    )

    # 3 labels: Intercept, time, ramp
    assert len(result.labels) == 3
    assert any("ramp" in label for label in result.labels)
    assert not any("step" in label for label in result.labels)


def test_piecewise_its_ols_mixed_effects_per_intervention():
    """Test different effects per intervention (key new capability)."""
    df, _ = generate_piecewise_its_data(
        N=150,
        interruption_times=[50, 100],
        level_changes=[5.0, 3.0],
        slope_changes=[0.0, 0.1],  # No slope change at 50, slope change at 100
        noise_sigma=0.5,
        seed=42,
    )

    # Level change only at t=50, level + slope change at t=100
    result = cp.PiecewiseITS(
        df,
        formula="y ~ 1 + t + step(t, 50) + step(t, 100) + ramp(t, 100)",
        model=LinearRegression(),
    )

    # 5 labels: Intercept, t, step(50), step(100), ramp(100)
    assert len(result.labels) == 5
    # Check we have two step terms and one ramp term
    step_count = sum(1 for label in result.labels if "step" in label)
    ramp_count = sum(1 for label in result.labels if "ramp" in label)
    assert step_count == 2
    assert ramp_count == 1


def test_piecewise_its_ols_effect_consistency():
    """Test that effect = fitted - counterfactual for OLS models."""
    df, _ = generate_piecewise_its_data(
        N=100,
        interruption_times=[50],
        level_changes=[5.0],
        slope_changes=[0.2],
        noise_sigma=0.5,
        seed=42,
    )

    result = cp.PiecewiseITS(
        df,
        formula="y ~ 1 + t + step(t, 50) + ramp(t, 50)",
        model=LinearRegression(),
    ).fit()

    # Effect should equal fitted - counterfactual on the post-intervention
    # window, where both the fitted slice and the counterfactual are exposed
    bundle = result.result
    n_post = len(result.datapost)
    expected_effect = bundle.predictions_pre.isel(obs_ind=slice(-n_post, None)).isel(
        treated_units=0
    ) - bundle.predictions_post.isel(treated_units=0)
    np.testing.assert_allclose(bundle.impact_post, expected_effect)


def test_piecewise_its_ols_cumulative_effect():
    """Test cumulative effect computation for OLS models."""
    df, _ = generate_piecewise_its_data(
        N=100,
        interruption_times=[50],
        level_changes=[5.0],
        slope_changes=[0.2],
        noise_sigma=0.5,
        seed=42,
    )

    result = cp.PiecewiseITS(
        df,
        formula="y ~ 1 + t + step(t, 50) + ramp(t, 50)",
        model=LinearRegression(),
    ).fit()

    # Cumulative effect should be cumsum of the post-intervention effect
    expected_cumulative = np.cumsum(np.squeeze(result.result.impact_post))
    np.testing.assert_allclose(
        np.squeeze(result.result.impact_post_cumulative), expected_cumulative
    )


def test_piecewise_its_ols_plot():
    """Test plotting for OLS models."""
    df, _ = generate_piecewise_its_data(N=100, seed=42)

    result = cp.PiecewiseITS(
        df,
        formula="y ~ 1 + t + step(t, 50) + ramp(t, 50)",
        model=LinearRegression(),
    ).fit()

    fig, ax = result.plot()
    assert isinstance(fig, plt.Figure)
    assert len(ax) == 3  # Three subplots
    plt.close(fig)


def test_piecewise_its_ols_get_plot_data():
    """Test get_plot_data for OLS models."""
    df, _ = generate_piecewise_its_data(N=100, seed=42)

    result = cp.PiecewiseITS(
        df,
        formula="y ~ 1 + t + step(t, 50) + ramp(t, 50)",
        model=LinearRegression(),
    ).fit()

    plot_data = result.get_plot_data()
    assert isinstance(plot_data, pd.DataFrame)
    assert "t" in plot_data.columns
    assert "y" in plot_data.columns
    assert "fitted" in plot_data.columns
    assert "counterfactual" in plot_data.columns
    assert "effect" in plot_data.columns
    assert "cumulative_effect" in plot_data.columns


def test_piecewise_its_ols_summary():
    """Test summary method for OLS models."""
    df, _ = generate_piecewise_its_data(N=100, seed=42)

    result = cp.PiecewiseITS(
        df,
        formula="y ~ 1 + t + step(t, 50) + ramp(t, 50)",
        model=LinearRegression(),
    ).fit()

    # Should not raise
    result.summary()


def test_piecewise_its_extract_interruption_times():
    """Test that interruption times are correctly extracted from formula."""
    df, _ = generate_piecewise_its_data(N=150, seed=42)

    result = cp.PiecewiseITS(
        df,
        formula="y ~ 1 + t + step(t, 50) + ramp(t, 50) + step(t, 100)",
        model=LinearRegression(),
    )

    # Should extract unique thresholds: 50 and 100
    assert 50 in result.interruption_times
    assert 100 in result.interruption_times
    assert len(result.interruption_times) == 2


def _piecewise_post_window_frame(time, knots, time_col):
    """Build a series whose effect is the sum of unit steps at ``knots``."""
    time = pd.Series(time, name=time_col)
    if isinstance(knots[0], str):
        thresholds = pd.Series(pd.to_datetime(list(knots)))
    else:
        thresholds = pd.Series(knots, dtype=float)
    outcome = np.zeros(len(time), dtype=float)
    for threshold in thresholds:
        outcome += (time >= threshold).astype(float)
    return pd.DataFrame({time_col: time, "y": outcome}), thresholds


def _step_term(time_col, knot):
    if time_col == "date":
        return f"step(date, '{knot}')"
    return f"step(t, {knot})"


@pytest.mark.parametrize(
    ("time_col", "knots"),
    [
        ("t", (25, 10)),
        ("t", (12.5, 3.5)),
        ("t", (30, 4.25, 18)),
        ("date", ("2020-06-01", "2020-01-15", "2020-03-01")),
    ],
)
def test_piecewise_its_post_window_starts_at_earliest_interruption(time_col, knots):
    """Post window starts at the earliest knot, not the first formula term."""
    if time_col == "date":
        time = pd.date_range("2020-01-01", periods=200, freq="D")
    else:
        time = np.unique(
            np.concatenate([np.arange(0, 40), np.asarray(knots, dtype=float)])
        )

    df, thresholds = _piecewise_post_window_frame(time, knots, time_col)
    earliest = min(thresholds)
    # The cited failure is formula order. Every case keeps a later knot first.
    assert thresholds.iloc[0] != earliest

    result = cp.PiecewiseITS(
        df,
        formula="y ~ 1 + " + " + ".join(_step_term(time_col, knot) for knot in knots),
        model=LinearRegression(),
    ).fit()

    assert result.interruption_times[0] != earliest
    post = df.loc[df[time_col] >= earliest]
    assert result.datapost[time_col].iloc[0] == earliest
    pd.testing.assert_series_equal(
        result.datapost[time_col].reset_index(drop=True),
        post[time_col].reset_index(drop=True),
        check_names=False,
    )

    summary = result.effect_summary(relative=False)
    post_outcome = post["y"].to_numpy()
    assert summary.table.loc["average", "mean"] == pytest.approx(post_outcome.mean())
    assert summary.table.loc["cumulative", "mean"] == pytest.approx(post_outcome.sum())


def test_piecewise_its_cited_formula_order_probe():
    """The reported probe: later knot first, effects 1 at 10 and 2 at 25."""
    t = np.arange(40)
    df = pd.DataFrame({"t": t, "y": 1 * (t >= 10) + 2 * (t >= 25)})
    result = cp.PiecewiseITS(
        df,
        formula="y ~ 1 + step(t, 25) + step(t, 10)",
        model=LinearRegression(),
    ).fit()

    assert result.interruption_times == [25, 10]
    assert result.datapost["t"].iloc[0] == 10
    assert len(result.datapost) == 30
    summary = result.effect_summary(relative=False)
    assert summary.table.loc["average", "mean"] == pytest.approx(2)
    assert summary.table.loc["cumulative", "mean"] == pytest.approx(60)


def test_effect_summary_windows_formula_time_column_not_range_index():
    """A numeric window follows the formula time column, not the RangeIndex.

    Weeks 1..40 live in ``week`` while the frame keeps a default RangeIndex.
    Index labels 20..22 are weeks 21..23. The window must sum weeks 20..22.
    """
    week = np.arange(1, 41)
    y = np.where(week >= 20, 10 + (week - 20), 10).astype(float)
    df = pd.DataFrame({"week": week, "y": y})
    result = cp.PiecewiseITS(
        df,
        formula="y ~ 1 + step(week, 20) + ramp(week, 20)",
        model=LinearRegression(),
    ).fit()

    summary = result.effect_summary(window=(20, 22), relative=False)
    selected = result.datapost.loc[
        (result.datapost["week"] >= 20) & (result.datapost["week"] <= 22)
    ]
    # Neighboring RangeIndex rows 20..22 are weeks 21..23 (effects 1+2+3).
    assert list(selected["week"]) == [20, 21, 22]
    assert summary.table.loc["cumulative", "mean"] == pytest.approx(3.0)
    assert summary.table.loc["cumulative", "mean"] != pytest.approx(6.0)
    assert "Post-period (20 to 22)" in summary.text
    assert result.result.impact_post.coords["obs_ind"].values.tolist()[:3] == [
        20,
        21,
        22,
    ]


@pytest.mark.parametrize(
    ("window", "selected_times"),
    [("post", [3, 4, 5, 6, 7]), (slice(3, 7, 2), [3, 5])],
)
def test_effect_summary_windows_unsorted_formula_times_in_time_order(
    window, selected_times
):
    """Order the window by time and keep each impact with its counterfactual."""
    time = np.array([1, 2, 6, 5, 4, 3, 7])
    response = 10 + time + 2 * (time >= 3) + 2 * np.maximum(time - 3, 0)
    result = cp.PiecewiseITS(
        pd.DataFrame({"t": time, "y": response}),
        formula="y ~ 1 + t + step(t, 3) + ramp(t, 3)",
        model=LinearRegression(fit_intercept=False),
    ).fit()

    summary = result.effect_summary(window=window)
    selected = np.asarray(selected_times)
    impact = 2 + 2 * (selected - 3)
    assert f"Post-period ({selected[0]} to {selected[-1]})" in summary.text
    assert summary.table.loc["cumulative", "mean"] == pytest.approx(impact.sum())
    assert summary.table.loc["average", "relative_mean"] == pytest.approx(
        np.mean(impact / (10 + selected)) * 100
    )


def test_effect_summary_date_window_uses_date_column():
    """A date window on a date column selects those dates and the prose names them."""
    dates = pd.date_range("2020-01-01", periods=100, freq="D")
    t_numeric = np.arange(100)
    y = 10 + (t_numeric >= 50).astype(float)
    df = pd.DataFrame({"date": dates, "y": y})
    result = cp.PiecewiseITS(
        df,
        formula="y ~ 1 + step(date, '2020-02-20')",
        model=LinearRegression(),
    ).fit()

    summary = result.effect_summary(window=("2020-02-20", "2020-03-01"), relative=False)
    assert "2020-02-20" in summary.text
    assert "2020-03-01" in summary.text
    assert "Post-period (50 to 99)" not in summary.text
    assert summary.table.loc["cumulative", "mean"] == pytest.approx(11.0)
    assert isinstance(result.datapost.index, pd.DatetimeIndex)
    assert result.datapost.index.min() == pd.Timestamp("2020-02-20")
    assert result.datapost.index.max() == pd.Timestamp("2020-04-09")


def test_piecewise_its_timezone_aware_string_threshold():
    """A timezone-aware column accepts the same wall-time string as step()."""
    dates = pd.date_range("2020-01-01", periods=40, freq="D", tz="America/New_York")
    df = pd.DataFrame({"date": dates, "y": np.arange(len(dates), dtype=float)})
    result = cp.PiecewiseITS(
        df,
        formula="y ~ 1 + step(date, '2020-01-15')",
        model=LinearRegression(),
    ).fit()

    expected = pd.Timestamp("2020-01-15", tz="America/New_York")
    assert result.interruption_times == [expected]
    assert result.datapost["date"].iloc[0] == expected
    assert result.datapost.index[0] == expected
    assert result.result.impact_post.sizes["obs_ind"] == len(result.datapost)
    assert pd.Timestamp(result.result.impact_post.coords["obs_ind"].values[0]) == (
        expected.tz_convert("UTC").tz_localize(None)
    )


def test_piecewise_its_aware_threshold_converts_into_column_zone():
    """An aware threshold is converted into the time column's zone."""
    dates = pd.date_range("2020-01-01", periods=40, freq="D", tz="America/New_York")
    df = pd.DataFrame({"date": dates, "y": np.arange(len(dates), dtype=float)})
    result = cp.PiecewiseITS(
        df,
        formula="y ~ 1 + step(date, '2020-01-15T05:00:00+00:00')",
        model=LinearRegression(),
    )

    expected = pd.Timestamp("2020-01-15", tz="America/New_York")
    assert result.interruption_times == [expected]
    assert result.datapost["date"].iloc[0] == expected


def test_piecewise_its_rejects_duplicate_times():
    """Duplicate formula times cannot be the effect window."""
    df = pd.DataFrame({"week": [1, 2, 2, 3], "y": [0.0, 1.0, 1.0, 2.0]})
    with pytest.raises(FormulaException, match="duplicate"):
        cp.PiecewiseITS(
            df,
            formula="y ~ 1 + step(week, 2)",
            model=LinearRegression(),
        )


def test_piecewise_its_repeated_missing_times_are_not_duplicates():
    """Two missing clocks still construct; two identical observed times do not."""
    frames = (
        pd.DataFrame(
            {"t": [1.0, 2.0, np.nan, np.nan, 4.0], "y": [0.0, 1.0, 2.0, 3.0, 4.0]}
        ),
        pd.DataFrame(
            {
                "t": pd.Series([1, 2, pd.NA, pd.NA, 4], dtype="Int64"),
                "y": [0.0, 1.0, 2.0, 3.0, 4.0],
            }
        ),
        pd.DataFrame(
            {
                "date": [
                    pd.Timestamp("2020-01-01"),
                    pd.NaT,
                    pd.NaT,
                    pd.Timestamp("2020-01-04"),
                ],
                "y": [0.0, 1.0, 2.0, 3.0],
            }
        ),
    )
    formulas = (
        "y ~ 1 + step(t, 2)",
        "y ~ 1 + step(t, 2)",
        "y ~ 1 + step(date, '2020-01-02')",
    )
    for df, formula in zip(frames, formulas, strict=True):
        result = cp.PiecewiseITS(df, formula=formula, model=LinearRegression())
        assert result.datapost[result.time_col].notna().all()
        assert result.datapost[result.time_col].is_unique

    with pytest.raises(FormulaException, match="duplicate observed times"):
        cp.PiecewiseITS(
            pd.DataFrame({"week": [1, 2, 2, 3], "y": [0.0, 1.0, 1.0, 2.0]}),
            formula="y ~ 1 + step(week, 2)",
            model=LinearRegression(),
        )


def test_piecewise_its_all_missing_datetime_cannot_place_threshold():
    """A datetime column with no observed times cannot locate a threshold."""
    df = pd.DataFrame({"date": pd.Series([pd.NaT, pd.NaT]), "y": [0.0, 1.0]})
    with pytest.raises(FormulaException, match="no non-null values"):
        cp.PiecewiseITS(
            df,
            formula="y ~ 1 + step(date, '2020-01-15')",
            model=LinearRegression(),
        )


def test_piecewise_its_empty_post_window_still_constructs():
    """An interruption after every observed time leaves an empty post window."""
    df = pd.DataFrame({"t": [1, 2, 3], "y": [0.0, 1.0, 2.0]})
    result = cp.PiecewiseITS(
        df,
        formula="y ~ 1 + step(t, 10)",
        model=LinearRegression(),
    )
    assert result.datapost.empty
    assert result.datapost.index.name == "obs_ind"


def test_piecewise_its_names_index_when_no_interruptions_remain():
    """The empty-interruption branch still names the post index."""
    df = pd.DataFrame({"t": [0, 1], "y": [0.0, 1.0]})
    result = cp.PiecewiseITS(
        df,
        formula="y ~ 1 + step(t, 1)",
        model=LinearRegression(),
    )
    result.interruption_times = []
    result._create_post_intervention_attributes()
    assert result.datapost.empty
    assert result.datapost.index.name == "obs_ind"


def test_effect_summary_unchanged_when_time_column_is_the_index():
    """A time column that already equals the index keeps that index."""
    t = np.arange(40)
    df = pd.DataFrame({"t": t, "y": np.where(t >= 10, t - 10, 0).astype(float)})
    result = cp.PiecewiseITS(
        df,
        formula="y ~ 1 + step(t, 10) + ramp(t, 10)",
        model=LinearRegression(),
    ).fit()

    assert result.datapost.index.equals(pd.RangeIndex(10, 40, name="obs_ind"))
    summary = result.effect_summary(window=(10, 12), relative=False)
    assert summary.table.loc["cumulative", "mean"] == pytest.approx(3.0)


def test_effect_summary_does_not_window_polars_range_index():
    """Polars has no index; do not window the RangeIndex ``to_pandas`` assigns."""
    pl = pytest.importorskip("polars")
    week = np.arange(1, 41)
    frame = pl.DataFrame(
        {
            "week": week,
            "y": np.where(week >= 20, (week - 20).astype(float), 0.0),
        }
    )
    result = cp.PiecewiseITS(
        frame,
        formula="y ~ 1 + step(week, 20) + ramp(week, 20)",
        model=LinearRegression(),
    ).fit()

    summary = result.effect_summary(window=(20, 22), relative=False)
    assert summary.table.loc["cumulative", "mean"] == pytest.approx(3.0)
    assert result.datapost.index.tolist()[:3] == [20, 21, 22]


# ==============================================================================
# Integration tests with PyMC model
# ==============================================================================


@pytest.mark.integration
def test_piecewise_its_pymc_single_interruption(mock_pymc_sample):
    """Test PiecewiseITS with PyMC model and single interruption."""
    df, _ = generate_piecewise_its_data(
        N=100,
        interruption_times=[50],
        level_changes=[5.0],
        slope_changes=[0.2],
        noise_sigma=0.5,
        seed=42,
    )

    result = cp.PiecewiseITS(
        df,
        formula="y ~ 1 + t + step(t, 50) + ramp(t, 50)",
        model=cp.pymc_models.LinearRegression(sample_kwargs=sample_kwargs),
    ).fit()

    assert isinstance(result, cp.PiecewiseITS)
    assert len(result.idata.posterior.coords["chain"]) == sample_kwargs["chains"]
    assert len(result.idata.posterior.coords["draw"]) == sample_kwargs["draws"]


@pytest.mark.integration
def test_piecewise_its_pymc_multiple_interruptions(mock_pymc_sample):
    """Test PiecewiseITS with PyMC model and multiple interruptions."""
    df, _ = generate_piecewise_its_data(
        N=150,
        interruption_times=[50, 100],
        level_changes=[3.0, -2.0],
        slope_changes=[0.1, -0.15],
        noise_sigma=0.5,
        seed=42,
    )

    result = cp.PiecewiseITS(
        df,
        formula="y ~ 1 + t + step(t, 50) + ramp(t, 50) + step(t, 100) + ramp(t, 100)",
        model=cp.pymc_models.LinearRegression(sample_kwargs=sample_kwargs),
    )

    assert isinstance(result, cp.PiecewiseITS)
    # 6 labels: Intercept, t, step(50), ramp(50), step(100), ramp(100)
    assert len(result.labels) == 6


@pytest.mark.integration
def test_piecewise_its_pymc_level_only(mock_pymc_sample):
    """Test PiecewiseITS with PyMC model and level change only."""
    df, _ = generate_piecewise_its_data(
        N=100,
        interruption_times=[50],
        level_changes=[5.0],
        slope_changes=[0.0],
        noise_sigma=0.5,
        seed=42,
    )

    result = cp.PiecewiseITS(
        df,
        formula="y ~ 1 + t + step(t, 50)",
        model=cp.pymc_models.LinearRegression(sample_kwargs=sample_kwargs),
    )

    # 3 labels: Intercept, time, step
    assert len(result.labels) == 3


@pytest.mark.integration
def test_piecewise_its_pymc_slope_only(mock_pymc_sample):
    """Test PiecewiseITS with PyMC model and slope change only."""
    df, _ = generate_piecewise_its_data(
        N=100,
        interruption_times=[50],
        level_changes=[0.0],
        slope_changes=[0.2],
        noise_sigma=0.5,
        seed=42,
    )

    result = cp.PiecewiseITS(
        df,
        formula="y ~ 1 + t + ramp(t, 50)",
        model=cp.pymc_models.LinearRegression(sample_kwargs=sample_kwargs),
    )

    # 3 labels: Intercept, time, ramp
    assert len(result.labels) == 3


@pytest.mark.integration
def test_piecewise_its_pymc_plot(mock_pymc_sample):
    """Test plotting for PyMC models."""
    df, _ = generate_piecewise_its_data(N=100, seed=42)

    result = cp.PiecewiseITS(
        df,
        formula="y ~ 1 + t + step(t, 50) + ramp(t, 50)",
        model=cp.pymc_models.LinearRegression(sample_kwargs=sample_kwargs),
    ).fit()

    fig, ax = result.plot()
    assert isinstance(fig, plt.Figure)
    assert len(ax) == 3  # Three subplots
    plt.close(fig)


@pytest.mark.integration
def test_piecewise_its_pymc_get_plot_data(mock_pymc_sample):
    """Test get_plot_data for PyMC models."""
    df, _ = generate_piecewise_its_data(N=100, seed=42)

    result = cp.PiecewiseITS(
        df,
        formula="y ~ 1 + t + step(t, 50) + ramp(t, 50)",
        model=cp.pymc_models.LinearRegression(sample_kwargs=sample_kwargs),
    ).fit()

    plot_data = result.get_plot_data()
    assert isinstance(plot_data, pd.DataFrame)
    assert "t" in plot_data.columns
    assert "y" in plot_data.columns
    assert "fitted" in plot_data.columns
    assert "counterfactual" in plot_data.columns
    assert "effect" in plot_data.columns
    for series in ["fitted", "counterfactual", "effect", "cumulative_effect"]:
        lower = f"{series}_hdi_lower_94"
        upper = f"{series}_hdi_upper_94"
        assert lower in plot_data.columns
        assert upper in plot_data.columns
        assert len(plot_data[lower]) == len(plot_data)
        assert (plot_data[lower] <= plot_data[upper]).all()


@pytest.mark.integration
def test_piecewise_its_pymc_summary(mock_pymc_sample):
    """Test summary method for PyMC models."""
    df, _ = generate_piecewise_its_data(N=100, seed=42)

    result = cp.PiecewiseITS(
        df,
        formula="y ~ 1 + t + step(t, 50) + ramp(t, 50)",
        model=cp.pymc_models.LinearRegression(sample_kwargs=sample_kwargs),
    ).fit()

    # Should not raise
    result.summary()


# ==============================================================================
# Test with control variables (via formula)
# ==============================================================================


def test_piecewise_its_with_controls():
    """Test PiecewiseITS with control variables in formula."""
    np.random.seed(42)
    N = 100
    t = np.arange(N)
    control_var = np.random.randn(N)
    y = 10 + 0.1 * t + 2 * control_var + 5 * (t >= 50) + np.random.randn(N)

    df = pd.DataFrame({"t": t, "y": y, "control": control_var})

    result = cp.PiecewiseITS(
        df,
        formula="y ~ 1 + t + step(t, 50) + control",
        model=LinearRegression(),
    )

    # 4 labels: Intercept, time, step, control
    assert len(result.labels) == 4
    assert "control" in result.labels


def test_piecewise_its_with_categorical_control():
    """Test PiecewiseITS with categorical control (seasonality)."""
    np.random.seed(42)
    N = 120
    t = np.arange(N)
    month = np.tile(np.arange(1, 13), 10)  # 10 years of monthly data
    y = 10 + 0.1 * t + np.sin(month * np.pi / 6) + 5 * (t >= 60) + np.random.randn(N)

    df = pd.DataFrame({"t": t, "y": y, "month": month})

    result = cp.PiecewiseITS(
        df,
        formula="y ~ 1 + t + step(t, 60) + C(month)",
        model=LinearRegression(),
    )

    # Should have many labels due to categorical expansion
    assert len(result.labels) > 4  # Intercept + t + step + 11 month dummies


# ==============================================================================
# Test with datetime index
# ==============================================================================


def test_piecewise_its_datetime_time():
    """Test PiecewiseITS with datetime time column."""
    np.random.seed(42)
    dates = pd.date_range("2020-01-01", periods=100, freq="D")
    t_numeric = np.arange(100)
    y = 10 + 0.1 * t_numeric + 5 * (t_numeric >= 50) + np.random.randn(100)

    df = pd.DataFrame({"date": dates, "y": y})

    result = cp.PiecewiseITS(
        df,
        formula="y ~ 1 + step(date, '2020-02-20') + ramp(date, '2020-02-20')",
        model=LinearRegression(),
    )

    assert isinstance(result, cp.PiecewiseITS)
    # Check interruption times extracted correctly
    assert pd.Timestamp("2020-02-20") in result.interruption_times


def test_piecewise_its_datetime_multiple_interruptions():
    """Test PiecewiseITS with datetime and multiple interruptions."""
    np.random.seed(42)
    dates = pd.date_range("2020-01-01", periods=150, freq="D")
    t_numeric = np.arange(150)
    y = (
        10
        + 0.1 * t_numeric
        + 3 * (t_numeric >= 50)
        + 5 * (t_numeric >= 100)
        + np.random.randn(150)
    )

    df = pd.DataFrame({"date": dates, "y": y})

    result = cp.PiecewiseITS(
        df,
        formula="y ~ 1 + step(date, '2020-02-20') + step(date, '2020-04-10')",
        model=LinearRegression(),
    )

    assert len(result.interruption_times) == 2


# ==============================================================================
# Test effect_summary compatibility
# ==============================================================================


def test_piecewise_its_effect_summary_ols():
    """Test that effect_summary works for PiecewiseITS with OLS model."""
    np.random.seed(42)
    t = np.arange(100)
    y = (
        10
        + 0.1 * t
        + 5 * (t >= 50)
        + 0.2 * np.maximum(0, t - 50)
        + np.random.randn(100)
    )
    df = pd.DataFrame({"t": t, "y": y})

    result = cp.PiecewiseITS(
        df,
        formula="y ~ 1 + t + step(t, 50) + ramp(t, 50)",
        model=LinearRegression(),
    ).fit()

    # effect_summary should not raise an error
    summary = result.effect_summary()

    # Check that summary has expected attributes
    assert hasattr(summary, "table")
    assert hasattr(summary, "text")

    # Check table has expected rows
    assert "average" in summary.table.index
    assert "cumulative" in summary.table.index

    # Check table has expected columns for OLS
    assert "mean" in summary.table.columns
    assert "ci_lower" in summary.table.columns
    assert "ci_upper" in summary.table.columns

    # Text should not be empty
    assert len(summary.text) > 0
    assert "Post-period" in summary.text


def test_piecewise_its_effect_summary_pymc():
    """Test that effect_summary works for PiecewiseITS with PyMC model."""
    np.random.seed(42)
    t = np.arange(100)
    y = (
        10
        + 0.1 * t
        + 5 * (t >= 50)
        + 0.2 * np.maximum(0, t - 50)
        + np.random.randn(100)
    )
    df = pd.DataFrame({"t": t, "y": y})

    result = cp.PiecewiseITS(
        df,
        formula="y ~ 1 + t + step(t, 50) + ramp(t, 50)",
        model=cp.pymc_models.LinearRegression(
            sample_kwargs={"random_seed": 42, "progressbar": False, **sample_kwargs}
        ),
    ).fit()

    # effect_summary should not raise an error
    summary = result.effect_summary()

    # Check that summary has expected attributes
    assert hasattr(summary, "table")
    assert hasattr(summary, "text")

    # Check table has expected rows
    assert "average" in summary.table.index
    assert "cumulative" in summary.table.index

    # Check table has expected columns for PyMC
    assert "mean" in summary.table.columns
    assert "hdi_lower" in summary.table.columns
    assert "hdi_upper" in summary.table.columns

    # Text should not be empty
    assert len(summary.text) > 0
    assert "Post-period" in summary.text


def test_piecewise_its_effect_summary_period_not_supported():
    """Test that period kwarg raises clear error for PiecewiseITS."""
    np.random.seed(42)
    t = np.arange(100)
    y = 10 + 0.1 * t + 5 * (t >= 50) + np.random.randn(100)
    df = pd.DataFrame({"t": t, "y": y})

    result = cp.PiecewiseITS(
        df,
        formula="y ~ 1 + t + step(t, 50)",
        model=LinearRegression(),
    )

    with pytest.raises(ValueError, match="period is not supported for PiecewiseITS"):
        result.effect_summary(period="post")


def test_piecewise_its_post_impact_attributes():
    """Test that PiecewiseITS creates post_impact and datapost attributes."""
    np.random.seed(42)
    t = np.arange(100)
    y = 10 + 0.1 * t + 5 * (t >= 50) + np.random.randn(100)
    df = pd.DataFrame({"t": t, "y": y})

    result = cp.PiecewiseITS(
        df,
        formula="y ~ 1 + t + step(t, 50)",
        model=LinearRegression(),
    ).fit()

    # Check that the post-intervention containers and datapost are created
    assert hasattr(result.result, "impact_post")
    assert hasattr(result, "datapost")
    assert hasattr(result.result, "predictions_post")

    # datapost should have 50 rows (t >= 50)
    assert len(result.datapost) == 50

    # post_impact should have same length as datapost
    assert result.result.impact_post.sizes["obs_ind"] == len(result.datapost)

    # post_pred should have same length as datapost
    assert result.result.predictions_post.sizes["obs_ind"] == len(result.datapost)


# ==============================================================================
# Additional coverage tests
# ==============================================================================


def test_piecewise_its_class_attributes():
    """Test that class-level attributes are correctly set."""
    assert cp.PiecewiseITS.supports_ols is True
    assert cp.PiecewiseITS.supports_bayes is True


def test_piecewise_its_instance_attributes():
    """Test that instance attributes are correctly created."""
    df, _ = generate_piecewise_its_data(N=100, seed=42)

    result = cp.PiecewiseITS(
        df,
        formula="y ~ 1 + t + step(t, 50) + ramp(t, 50)",
        model=LinearRegression(),
    )

    # Check expt_type is set as an instance attribute
    assert result.expt_type == "Piecewise Interrupted Time Series"

    # Check formula and time column extraction
    assert result.formula == "y ~ 1 + t + step(t, 50) + ramp(t, 50)"
    assert result.time_col == "t"
    assert result.outcome_variable_name == "y"

    # Check design Dataset contains X and y DataArrays
    assert hasattr(result, "design")
    assert "X" in result.design
    assert "y" in result.design
    assert "obs_ind" in result.design["X"].dims
    assert "coeffs" in result.design["X"].dims

    # Check design info stored
    assert hasattr(result, "_x_design_info")
    assert hasattr(result, "_y_design_info")


def test_piecewise_its_float_threshold():
    """Test formula parsing with float threshold values."""
    np.random.seed(42)
    t = np.arange(100).astype(float)
    y = 10 + 0.1 * t + 5 * (t >= 50.5) + np.random.randn(100)
    df = pd.DataFrame({"t": t, "y": y})

    result = cp.PiecewiseITS(
        df,
        formula="y ~ 1 + t + step(t, 50.5) + ramp(t, 50.5)",
        model=LinearRegression(),
    )

    # Float threshold should be extracted correctly
    assert 50.5 in result.interruption_times


def test_piecewise_its_summary_with_round_to():
    """Test summary method with explicit round_to parameter."""
    df, _ = generate_piecewise_its_data(N=100, seed=42)

    result = cp.PiecewiseITS(
        df,
        formula="y ~ 1 + t + step(t, 50) + ramp(t, 50)",
        model=LinearRegression(),
    ).fit()

    # Should not raise with explicit round_to
    result.summary(round_to=3)


def test_piecewise_its_plot_with_round_to():
    """Test plotting with explicit round_to parameter."""
    df, _ = generate_piecewise_its_data(N=100, seed=42)

    result = cp.PiecewiseITS(
        df,
        formula="y ~ 1 + t + step(t, 50) + ramp(t, 50)",
        model=LinearRegression(),
    ).fit()

    fig, ax = result.plot(round_to=3)
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def test_piecewise_its_ols_multiple_interruptions_plot():
    """Test plotting with multiple interruptions for OLS models."""
    df, _ = generate_piecewise_its_data(
        N=150,
        interruption_times=[50, 100],
        level_changes=[3.0, 2.0],
        slope_changes=[0.1, 0.05],
        seed=42,
    )

    result = cp.PiecewiseITS(
        df,
        formula="y ~ 1 + t + step(t, 50) + ramp(t, 50) + step(t, 100) + ramp(t, 100)",
        model=LinearRegression(),
    ).fit()

    fig, ax = result.plot()
    assert isinstance(fig, plt.Figure)
    assert len(ax) == 3
    plt.close(fig)


def test_piecewise_its_datetime_plot():
    """Test plotting with datetime time column."""
    np.random.seed(42)
    dates = pd.date_range("2020-01-01", periods=100, freq="D")
    t_numeric = np.arange(100)
    y = 10 + 0.1 * t_numeric + 5 * (t_numeric >= 50) + np.random.randn(100)

    df = pd.DataFrame({"date": dates, "y": y})

    result = cp.PiecewiseITS(
        df,
        formula="y ~ 1 + step(date, '2020-02-20') + ramp(date, '2020-02-20')",
        model=LinearRegression(),
    ).fit()

    # Plotting with datetime thresholds should work
    fig, ax = result.plot()
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


@pytest.mark.integration
def test_piecewise_its_pymc_get_plot_data_custom_hdi(mock_pymc_sample):
    """Test get_plot_data with custom hdi_prob for PyMC models."""
    df, _ = generate_piecewise_its_data(N=100, seed=42)

    result = cp.PiecewiseITS(
        df,
        formula="y ~ 1 + t + step(t, 50) + ramp(t, 50)",
        model=cp.pymc_models.LinearRegression(sample_kwargs=sample_kwargs),
    ).fit()

    # Test with different hdi_prob
    plot_data = result.get_plot_data(hdi_prob=0.89)
    assert isinstance(plot_data, pd.DataFrame)

    # Check HDI columns have correct naming based on hdi_prob
    assert "fitted_hdi_lower_89" in plot_data.columns
    assert "fitted_hdi_upper_89" in plot_data.columns
    assert "effect_hdi_lower_89" in plot_data.columns
    assert "effect_hdi_upper_89" in plot_data.columns
    assert "cumulative_effect_hdi_lower_89" in plot_data.columns
    assert "cumulative_effect_hdi_upper_89" in plot_data.columns
    assert "counterfactual_hdi_lower_89" in plot_data.columns
    assert "counterfactual_hdi_upper_89" in plot_data.columns


@pytest.mark.integration
def test_piecewise_its_pymc_multiple_interruptions_plot(mock_pymc_sample):
    """Test plotting with multiple interruptions for PyMC models."""
    df, _ = generate_piecewise_its_data(
        N=150,
        interruption_times=[50, 100],
        level_changes=[3.0, 2.0],
        slope_changes=[0.1, 0.05],
        seed=42,
    )

    result = cp.PiecewiseITS(
        df,
        formula="y ~ 1 + t + step(t, 50) + ramp(t, 50) + step(t, 100) + ramp(t, 100)",
        model=cp.pymc_models.LinearRegression(sample_kwargs=sample_kwargs),
    ).fit()

    fig, ax = result.plot()
    assert isinstance(fig, plt.Figure)
    assert len(ax) == 3
    plt.close(fig)


@pytest.mark.integration
def test_piecewise_its_pymc_post_impact_attributes(mock_pymc_sample):
    """Test post_impact attributes for PyMC models."""
    np.random.seed(42)
    t = np.arange(100)
    y = 10 + 0.1 * t + 5 * (t >= 50) + np.random.randn(100)
    df = pd.DataFrame({"t": t, "y": y})

    result = cp.PiecewiseITS(
        df,
        formula="y ~ 1 + t + step(t, 50)",
        model=cp.pymc_models.LinearRegression(sample_kwargs=sample_kwargs),
    ).fit()

    # Check the post-intervention containers exist
    assert hasattr(result.result, "impact_post")
    assert hasattr(result, "datapost")
    assert hasattr(result.result, "predictions_post")

    # datapost should have 50 rows (t >= 50)
    assert len(result.datapost) == 50

    assert result.result.predictions_post.dims == (
        "chain",
        "draw",
        "obs_ind",
        "treated_units",
    )
    assert result.result.predictions_post.sizes["obs_ind"] == len(result.datapost)


def test_piecewise_its_datetime_post_intervention_attributes():
    """Test post_intervention attributes with datetime threshold."""
    np.random.seed(42)
    dates = pd.date_range("2020-01-01", periods=100, freq="D")
    t_numeric = np.arange(100)
    y = 10 + 0.1 * t_numeric + 5 * (t_numeric >= 50) + np.random.randn(100)

    df = pd.DataFrame({"date": dates, "y": y})

    result = cp.PiecewiseITS(
        df,
        formula="y ~ 1 + step(date, '2020-02-20') + ramp(date, '2020-02-20')",
        model=LinearRegression(),
    )

    # Check that datapost is correctly created with datetime threshold
    assert hasattr(result, "datapost")
    assert len(result.datapost) == 50  # 2020-02-20 is day 50


def test_piecewise_its_interruption_column_indices():
    """Test that interruption column indices are correctly identified."""
    df, _ = generate_piecewise_its_data(N=100, seed=42)

    result = cp.PiecewiseITS(
        df,
        formula="y ~ 1 + t + step(t, 50) + ramp(t, 50)",
        model=LinearRegression(),
    )

    # Should have 2 interruption columns (step and ramp)
    assert len(result._interruption_cols) == 2

    # Labels at those indices should contain step or ramp
    for idx in result._interruption_cols:
        label = result.labels[idx]
        assert "step(" in label or "ramp(" in label


def test_piecewise_its_counterfactual_zeros_interruption_terms():
    """Test that counterfactual correctly zeros out interruption terms."""
    df, _ = generate_piecewise_its_data(
        N=100,
        interruption_times=[50],
        level_changes=[5.0],
        slope_changes=[0.2],
        noise_sigma=0.0,  # No noise for deterministic test
        seed=42,
    )

    result = cp.PiecewiseITS(
        df,
        formula="y ~ 1 + t + step(t, 50) + ramp(t, 50)",
        model=LinearRegression(),
    ).fit()

    # Pre-intervention: effect should be approximately 0
    pre_effect = result.result.impact_pre.isel(obs_ind=slice(0, 50))
    assert np.allclose(pre_effect, 0, atol=1e-10)

    # Post-intervention: effect should be non-zero
    post_effect = result.result.impact_pre.isel(obs_ind=slice(50, None))
    assert not np.allclose(post_effect, 0)


def test_piecewise_its_data_index_name():
    """Test that data index is correctly named 'obs_ind'."""
    df, _ = generate_piecewise_its_data(N=100, seed=42)

    result = cp.PiecewiseITS(
        df,
        formula="y ~ 1 + t + step(t, 50)",
        model=LinearRegression(),
    )

    assert result.data.index.name == "obs_ind"
    assert result.datapost.index.name == "obs_ind"


@pytest.mark.parametrize(
    "level_change,slope_change",
    [
        (5.0, 0.0),  # Level change only
        (0.0, 0.2),  # Slope change only
        (5.0, 0.2),  # Both
        (-3.0, -0.1),  # Negative effects
    ],
)
def test_piecewise_its_ols_various_effects(level_change, slope_change):
    """Parameterized test for various effect configurations."""
    df, _ = generate_piecewise_its_data(
        N=100,
        interruption_times=[50],
        level_changes=[level_change],
        slope_changes=[slope_change],
        noise_sigma=0.5,
        seed=42,
    )

    formula = "y ~ 1 + t"
    if level_change != 0:
        formula += " + step(t, 50)"
    if slope_change != 0:
        formula += " + ramp(t, 50)"

    # Need at least step or ramp
    if level_change == 0 and slope_change == 0:
        formula += " + step(t, 50)"

    result = cp.PiecewiseITS(df, formula=formula, model=LinearRegression()).fit()

    assert isinstance(result, cp.PiecewiseITS)
    assert result.result.score["unit_0_r2"] > 0.5  # Should have reasonable fit


@pytest.mark.parametrize(
    "n_interruptions,interruption_times,level_changes,slope_changes",
    [
        (1, [50], [5.0], [0.2]),
        (2, [30, 70], [3.0, 2.0], [0.1, 0.15]),
        (3, [25, 50, 75], [2.0, 3.0, 1.0], [0.05, 0.1, 0.08]),
    ],
)
def test_piecewise_its_ols_multiple_interruption_configs(
    n_interruptions, interruption_times, level_changes, slope_changes
):
    """Parameterized test for various numbers of interruptions."""
    df, _ = generate_piecewise_its_data(
        N=100,
        interruption_times=interruption_times,
        level_changes=level_changes,
        slope_changes=slope_changes,
        noise_sigma=0.5,
        seed=42,
    )

    # Build formula with all interruptions
    formula = "y ~ 1 + t"
    for t_k in interruption_times:
        formula += f" + step(t, {t_k}) + ramp(t, {t_k})"

    result = cp.PiecewiseITS(df, formula=formula, model=LinearRegression())

    assert len(result.interruption_times) == n_interruptions
    # 2 terms (step + ramp) per interruption + intercept + t
    assert len(result._interruption_cols) == 2 * n_interruptions


def test_generate_piecewise_its_data_slope_changes_mismatched():
    """Test that mismatched slope_changes length raises error."""
    with pytest.raises(ValueError, match="slope_changes length"):
        generate_piecewise_its_data(
            N=100,
            interruption_times=[50],
            level_changes=[5.0],
            slope_changes=[0.1, 0.2],  # Wrong length
        )


def test_generate_piecewise_its_data_default_values():
    """Test data generation with default values."""
    df, params = generate_piecewise_its_data(N=100, seed=42)

    # Check defaults are applied
    assert params["interruption_times"] == [50]
    assert params["level_changes"] == [5.0]
    assert params["slope_changes"] == [0.0]
    assert params["baseline_intercept"] == 10.0
    assert params["baseline_slope"] == 0.1
    assert params["noise_sigma"] == 1.0


def test_piecewise_its_unrecognized_model_type():
    """Test that unrecognized model type raises error."""
    df, _ = generate_piecewise_its_data(N=100, seed=42)

    # Create a model that is neither PyMCModel nor RegressorMixin
    class FakeModel:
        pass

    with pytest.raises(ValueError, match="Unsupported model type"):
        cp.PiecewiseITS(
            df,
            formula="y ~ 1 + t + step(t, 50)",
            model=FakeModel(),
        )


def test_piecewise_its_score_attribute_ols():
    """Test that score attribute is correctly computed for OLS."""
    df, _ = generate_piecewise_its_data(
        N=100,
        interruption_times=[50],
        level_changes=[5.0],
        slope_changes=[0.2],
        noise_sigma=0.1,  # Low noise for high R²
        seed=42,
    )

    result = cp.PiecewiseITS(
        df,
        formula="y ~ 1 + t + step(t, 50) + ramp(t, 50)",
        model=LinearRegression(),
    ).fit()

    assert list(result.result.score.index) == ["unit_0_r2"]
    assert 0 <= result.result.score["unit_0_r2"] <= 1


def test_piecewise_its_ols_model_without_fit_intercept():
    """Test OLS model that doesn't have fit_intercept attribute."""
    from sklearn.base import RegressorMixin

    df, _ = generate_piecewise_its_data(N=100, seed=42)

    class MinimalRegressor(RegressorMixin):
        """Minimal regressor without fit_intercept attribute."""

        def __init__(self):
            self.coef_ = None

        def fit(self, X, y):
            X = np.asarray(X)
            y = np.asarray(y)
            self.coef_ = np.linalg.lstsq(X, y, rcond=None)[0]
            return self

        def predict(self, X):
            X = np.asarray(X)
            return X @ self.coef_

        def score(self, X, y):
            X = np.asarray(X)
            y = np.asarray(y)
            pred = self.predict(X)
            ss_res = np.sum((y - pred) ** 2)
            ss_tot = np.sum((y - np.mean(y)) ** 2)
            return 1 - (ss_res / ss_tot)

    result = cp.PiecewiseITS(
        df,
        formula="y ~ 1 + t + step(t, 50)",
        model=MinimalRegressor(),
    )

    # Should work without fit_intercept attribute
    assert isinstance(result, cp.PiecewiseITS)


def test_piecewise_its_x_y_shapes():
    """Test that X and y have correct shapes."""
    df, _ = generate_piecewise_its_data(N=100, seed=42)

    result = cp.PiecewiseITS(
        df,
        formula="y ~ 1 + t + step(t, 50) + ramp(t, 50)",
        model=LinearRegression(),
    )

    # X should be (n_obs, n_coeffs)
    assert result.design["X"].shape == (100, 4)

    # y should be (n_obs, 1) for treated_units
    assert result.design["y"].shape == (100, 1)

    # Check coordinates
    assert list(result.design["X"].coords["coeffs"].values) == result.labels


def test_piecewise_its_y_pred_shape():
    """Test that y_pred has correct shape for OLS."""
    df, _ = generate_piecewise_its_data(N=100, seed=42)

    result = cp.PiecewiseITS(
        df,
        formula="y ~ 1 + t + step(t, 50)",
        model=LinearRegression(),
    ).fit()

    # y_pred should have same length as data
    assert len(np.squeeze(result.result.predictions_pre)) == 100


def test_piecewise_its_effect_pre_intervention_zero():
    """Test that effect is zero before first interruption."""
    df, _ = generate_piecewise_its_data(
        N=100,
        interruption_times=[50],
        level_changes=[5.0],
        slope_changes=[0.0],
        noise_sigma=0.0,  # No noise
        seed=42,
    )

    result = cp.PiecewiseITS(
        df,
        formula="y ~ 1 + t + step(t, 50)",
        model=LinearRegression(),
    ).fit()

    # Effect before interruption should be zero
    pre_effect = result.result.impact_pre.isel(obs_ind=slice(0, 50))
    np.testing.assert_allclose(pre_effect, 0, atol=1e-10)


def test_piecewise_its_get_plot_data_stores_attribute():
    """Test that get_plot_data stores result in plot_data attribute."""
    df, _ = generate_piecewise_its_data(N=100, seed=42)

    result = cp.PiecewiseITS(
        df,
        formula="y ~ 1 + t + step(t, 50)",
        model=LinearRegression(),
    ).fit()

    plot_df = result.get_plot_data()

    # plot_data is no longer cached on the experiment under the lazy
    # lifecycle: bind the returned frame instead
    assert isinstance(plot_df, pd.DataFrame)
    assert "effect" in plot_df.columns


def test_piecewise_its_step_variable_not_in_data():
    """Test that step/ramp variable not present in data raises FormulaException."""
    df = pd.DataFrame({"t": np.arange(100), "y": np.random.randn(100)})
    with pytest.raises(FormulaException, match="not present in the input data"):
        cp.PiecewiseITS(
            df,
            formula="y ~ 1 + t + step(missing_col, 50)",
            model=LinearRegression(),
        )


def test_piecewise_its_non_numeric_non_datetime_time():
    """Test that non-numeric, non-datetime time column raises FormulaException."""
    df = pd.DataFrame(
        {
            "t": [f"cat_{i}" for i in range(100)],
            "y": np.random.randn(100),
        }
    )
    with pytest.raises(FormulaException, match="must be numeric or datetime-like"):
        cp.PiecewiseITS(
            df,
            formula="y ~ 1 + step(t, 50)",
            model=LinearRegression(),
        )


def test_step_transform_chunked_data():
    """Test StepTransform with multiple memorize_chunk calls."""
    transform = StepTransform()
    x1 = np.array([0, 10, 20, 30, 40])
    x2 = np.array([50, 60, 70, 80, 90])
    threshold = 50

    transform.memorize_chunk(x1, threshold)
    transform.memorize_chunk(x2, threshold)
    transform.memorize_finish()

    result = transform.transform(np.concatenate([x1, x2]), threshold)
    expected = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    np.testing.assert_array_equal(result, expected)


def test_ramp_transform_chunked_data():
    """Test RampTransform with multiple memorize_chunk calls."""
    transform = RampTransform()
    x1 = np.array([0, 10, 20, 30, 40])
    x2 = np.array([50, 60, 70, 80, 90])
    threshold = 50

    transform.memorize_chunk(x1, threshold)
    transform.memorize_chunk(x2, threshold)
    transform.memorize_finish()

    result = transform.transform(np.concatenate([x1, x2]), threshold)
    expected = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 10.0, 20.0, 30.0, 40.0])
    np.testing.assert_array_equal(result, expected)


def test_step_transform_datetime_chunked():
    """Test StepTransform datetime chunked memorize_chunk for origin tracking."""
    transform = StepTransform()
    x1 = pd.date_range("2020-01-06", periods=5, freq="D")
    x2 = pd.date_range("2020-01-01", periods=5, freq="D")
    threshold = "2020-01-06"

    transform.memorize_chunk(x1, threshold)
    transform.memorize_chunk(x2, threshold)
    transform.memorize_finish()

    assert transform._origin == pd.Timestamp("2020-01-01")


def test_ramp_transform_datetime_chunked():
    """Test RampTransform datetime chunked memorize_chunk for origin tracking."""
    transform = RampTransform()
    x1 = pd.date_range("2020-01-06", periods=5, freq="D")
    x2 = pd.date_range("2020-01-01", periods=5, freq="D")
    threshold = "2020-01-06"

    transform.memorize_chunk(x1, threshold)
    transform.memorize_chunk(x2, threshold)
    transform.memorize_finish()

    assert transform._origin == pd.Timestamp("2020-01-01")


def test_step_transform_timestamp_threshold():
    """Test StepTransform with pd.Timestamp threshold directly."""
    transform = StepTransform()
    x = pd.date_range("2020-01-01", periods=10, freq="D")
    threshold = pd.Timestamp("2020-01-06")

    transform.memorize_chunk(x, threshold)
    transform.memorize_finish()

    result = transform.transform(x, threshold)
    expected = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    np.testing.assert_array_equal(result, expected)


def test_ramp_transform_timestamp_threshold():
    """Test RampTransform with pd.Timestamp threshold directly."""
    transform = RampTransform()
    x = pd.date_range("2020-01-01", periods=10, freq="D")
    threshold = pd.Timestamp("2020-01-06")

    transform.memorize_chunk(x, threshold)
    transform.memorize_finish()

    result = transform.transform(x, threshold)
    expected = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0])
    np.testing.assert_array_equal(result, expected)


def test_step_transform_datetime_series():
    """Test StepTransform with datetime as pd.Series (not DatetimeIndex)."""
    transform = StepTransform()
    x = pd.Series(pd.date_range("2020-01-01", periods=10, freq="D"))
    threshold = "2020-01-06"

    transform.memorize_chunk(x, threshold)
    transform.memorize_finish()

    result = transform.transform(x, threshold)
    expected = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    np.testing.assert_array_equal(result, expected)


def test_ramp_transform_datetime_series():
    """Test RampTransform with datetime as pd.Series (not DatetimeIndex)."""
    transform = RampTransform()
    x = pd.Series(pd.date_range("2020-01-01", periods=10, freq="D"))
    threshold = "2020-01-06"

    transform.memorize_chunk(x, threshold)
    transform.memorize_finish()

    result = transform.transform(x, threshold)
    expected = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0])
    np.testing.assert_array_equal(result, expected)


def test_piecewise_plot_data_uses_hdi_for_skewed_draws(monkeypatch):
    """Piecewise plot-data intervals retain the frozen 94% HDI, not an ETI."""
    from types import SimpleNamespace

    import xarray as xr

    rng = np.random.default_rng(99)

    def draws():
        return xr.DataArray(
            rng.exponential(size=(2, 200, 2)),
            dims=["chain", "draw", "obs_ind"],
        )

    def prediction_draws():
        return (
            draws()
            .expand_dims(treated_units=["unit_0"])
            .transpose("chain", "draw", "obs_ind", "treated_units")
        )

    y_pred_mu, y_cf_mu = [prediction_draws() for _ in range(2)]
    effect, cumulative_effect = [draws() for _ in range(2)]
    from causalpy.experiments._results import CausalResult

    bundle = CausalResult(
        predictions_pre=y_pred_mu,
        predictions_post=prediction_draws(),
        impact_pre=effect,
        impact_post=effect,
        impact_post_cumulative=cumulative_effect,
    )
    result = SimpleNamespace(
        time_col="time",
        outcome_variable_name="y",
        data=pd.DataFrame({"time": [0, 1]}),
        design=xr.Dataset(
            {"y": xr.DataArray([[0.0], [0.0]], dims=["obs_ind", "treated_units"])}
        ),
        _require_bundle=lambda group: bundle,
    )
    result._response_predictions = cp.PiecewiseITS._response_predictions.__get__(result)
    from causalpy.experiments import piecewise_its as piecewise_module

    probabilities = []
    original_hdi_bound_arrays = piecewise_module.hdi_bound_arrays

    def capture_hdi_bound_arrays(data, *, prob):
        probabilities.append(prob)
        return original_hdi_bound_arrays(data, prob=prob)

    monkeypatch.setattr(piecewise_module, "hdi_bound_arrays", capture_hdi_bound_arrays)

    plot_data = cp.PiecewiseITS.get_plot_data(result)
    observed = plot_data[["fitted_hdi_lower_94", "fitted_hdi_upper_94"]].to_numpy()
    expected = np.array(
        [
            [0.0007371251826613078, 2.9971247523110627],
            [0.0017155005389564901, 3.0300947898215806],
        ]
    )
    eti = np.quantile(
        y_pred_mu.isel(treated_units=0).values, [0.03, 0.97], axis=(0, 1)
    ).T

    np.testing.assert_allclose(observed, expected, rtol=1e-12, atol=1e-12)
    assert not np.allclose(observed, eti)
    custom_plot_data = cp.PiecewiseITS.get_plot_data(result, hdi_prob=0.89)

    assert probabilities == [0.94] * 4 + [0.89] * 4
    assert {
        "fitted_hdi_lower_89",
        "counterfactual_hdi_lower_89",
        "effect_hdi_lower_89",
        "cumulative_effect_hdi_lower_89",
    }.issubset(custom_plot_data.columns)
