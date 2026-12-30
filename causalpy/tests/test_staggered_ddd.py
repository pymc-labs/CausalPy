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
"""Tests for staggered difference-in-differences-in-differences."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from matplotlib import pyplot as plt
from sklearn.linear_model import LinearRegression

import causalpy as cp
from causalpy.data.simulate_data import generate_staggered_did_data

# Light draws check retrieval against the aggregated estimate, not calibration.
LIGHT_SAMPLE = {
    "tune": 20,
    "draws": 20,
    "chains": 2,
    "cores": 2,
    "progressbar": False,
}


def _panel(
    *,
    effect: float,
    sugar: str,
    unit_offset: int,
    seed: int,
    keep_never_treated: bool = True,
) -> pd.DataFrame:
    frame = generate_staggered_did_data(
        n_units=12,
        n_time_periods=8,
        treatment_cohorts={4: 6},
        treatment_effects={0: effect},
        sigma=0.05,
        seed=seed,
    )
    if not keep_never_treated:
        frame = frame.loc[np.isfinite(frame["treatment_time"])].copy()
    frame["unit"] = frame["unit"] + unit_offset
    frame["sugar"] = sugar
    return frame


def _stacked(**kwargs) -> pd.DataFrame:
    high = _panel(effect=4.0, sugar="high", unit_offset=0, seed=1, **kwargs)
    low = _panel(effect=1.0, sugar="low", unit_offset=100, seed=2, **kwargs)
    return pd.concat([high, low], ignore_index=True)


def _fit_ols(data: pd.DataFrame, **kwargs):
    return cp.StaggeredDifferenceInDifferencesInDifferences(
        data,
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        level_variable_name="sugar",
        treatment_time_variable_name="treatment_time",
        model=LinearRegression(),
        **kwargs,
    ).fit()


def test_contrast_draws_use_within_draw_differences():
    difference = cp.StaggeredDifferenceInDifferencesInDifferences.contrast_draws(
        np.array([7.0, 9.0, 11.0]),
        np.array([5.0, 3.0, 1.0]),
    )
    np.testing.assert_allclose(difference, [2.0, 6.0, 10.0])


def test_ols_public_draws_match_identified_estimates():
    result = _fit_ols(_stacked(), reference_level="low")
    for level, experiment in result.experiments.items():
        draws = experiment.att_event_time_draws()
        assert isinstance(draws, pd.Series)
        assert "chain" not in getattr(draws, "dims", ())
        identified = experiment.result.att_event_time
        identified = identified.loc[identified["identified"]]
        np.testing.assert_allclose(
            draws.to_numpy(),
            identified["att"].to_numpy(),
        )
        overall = experiment.att_overall_draws()
        assert isinstance(overall, float)
        post = identified.loc[identified["event_time"] >= 0, "att"]
        assert overall == pytest.approx(float(post.mean()))
        assert level in {"high", "low"}


def test_hand_computed_contrast_matches_public_draws():
    result = _fit_ols(_stacked(), contrasts=[("high", "low")])
    high = result.experiments["high"]
    low = result.experiments["low"]
    shared = sorted(
        set(high.att_event_time_draws().index) & set(low.att_event_time_draws().index)
    )
    expected = (
        high.att_event_time_draws().loc[shared] - low.att_event_time_draws().loc[shared]
    )
    table = result.contrast_att_event_time()
    assert table["level_a"].unique().tolist() == ["high"]
    assert table["level_b"].unique().tolist() == ["low"]
    np.testing.assert_allclose(table["att"].to_numpy(), expected.to_numpy())
    overall = result.contrast_att_overall()
    assert overall["att"].iloc[0] == pytest.approx(
        high.att_overall_draws() - low.att_overall_draws()
    )
    assert "att_lower" not in table.columns


def test_one_sided_unidentified_event_time_emits_no_contrast():
    high = _panel(effect=4.0, sugar="high", unit_offset=0, seed=3)
    low = _panel(
        effect=1.0,
        sugar="low",
        unit_offset=100,
        seed=4,
        keep_never_treated=False,
    )
    result = _fit_ols(pd.concat([high, low], ignore_index=True), reference_level="low")
    high_times = set(result.experiments["high"].att_event_time_draws().index)
    low_times = set(result.experiments["low"].att_event_time_draws().index)
    one_sided = high_times - low_times
    assert one_sided
    assert all(event_time >= 0 for event_time in one_sided)
    contrasted = set(result.contrast_att_event_time()["event_time"])
    assert one_sided.isdisjoint(contrasted)
    assert contrasted == high_times & low_times


def test_overall_keeps_each_levels_own_identified_post_periods():
    """Only the high group has a fourth period, with a larger effect."""
    data = _stacked()
    data = data.loc[(data.sugar == "high") | (data.time < 7)].copy()
    data["y"] = data.treated * (data.time == 7) * 8.0
    data["time"] = data.time / 2
    data["treatment_time"] = data.treatment_time / 2
    result = _fit_ols(data, reference_level="low")
    shared = result.contrast_att_event_time()
    np.testing.assert_array_equal(shared.event_time, np.arange(-2, 1.5, 0.5))
    np.testing.assert_allclose(shared.att, 0.0, atol=1e-10)
    # The high group's post ATTs are [0, 0, 0, 8], the low group's [0, 0, 0].
    assert result.contrast_att_overall().att.iloc[0] == pytest.approx(2.0)


def test_reference_level_returns_other_minus_reference_only():
    data = _stacked()
    mid = _panel(effect=2.0, sugar="mid", unit_offset=200, seed=5)
    data = pd.concat([data, mid], ignore_index=True)
    result = _fit_ols(data, reference_level="low")
    table = result.contrast_att_event_time()
    pairs = set(zip(table["level_a"], table["level_b"], strict=True))
    assert pairs == {("high", "low"), ("mid", "low")}
    only = _fit_ols(data, contrasts=[("mid", "high")])
    only_pairs = set(
        zip(
            only.contrast_att_event_time()["level_a"],
            only.contrast_att_event_time()["level_b"],
            strict=True,
        )
    )
    assert only_pairs == {("mid", "high")}


def test_mismatched_adoption_times_raise():
    data = _stacked()
    shifted = data.loc[data["sugar"] == "low", "treatment_time"]
    data.loc[data["sugar"] == "low", "treatment_time"] = shifted.replace({4: 5})
    with pytest.raises(cp.DataException, match="same adoption timing"):
        _fit_ols(data, reference_level="low")


@pytest.mark.parametrize("start", [pd.Timestamp("2026-01-01"), pd.Timedelta(0)])
def test_calendar_lags_must_compare_the_same_periods(start):
    data = _stacked()
    dates = start + pd.to_timedelta(np.arange(8), unit="D")
    data["time"] = dates[data.time]
    sentinel = dates[-1] + pd.Timedelta(days=1)
    data["treatment_time"] = data.treatment_time.map({4: dates[4], np.inf: sentinel})

    def without_low_period(period, event_window=None):
        panel = data.loc[(data.sugar != "low") | (data.time != dates[period])]
        return _fit_ols(
            panel,
            reference_level="low",
            never_treated_value=sentinel,
            event_window=event_window,
        )

    # Ending follow-up earlier preserves the shared lags. Skipping an
    # interior day would contrast day 6 with day 7 at event time one.
    fit = without_low_period(7)
    np.testing.assert_array_equal(
        fit.contrast_att_event_time().event_time, np.arange(-4, 3)
    )
    with pytest.raises(cp.DataException, match="calendar"):
        without_low_period(5)
    limited = without_low_period(5, event_window=(-1, 0))
    np.testing.assert_array_equal(limited.contrast_att_event_time().event_time, [-1, 0])


def test_overall_ols_points_are_not_connected():
    data = pd.concat(
        [_stacked(), _panel(effect=2.0, sugar="mid", unit_offset=200, seed=5)],
        ignore_index=True,
    )
    result = _fit_ols(data, reference_level="low")
    fig, axes = result.plot()
    overall_lines = [
        line for line in axes[2].get_lines() if not line.get_label().startswith("_")
    ]
    assert len(overall_lines) == 1
    assert overall_lines[0].get_linestyle() == "None"
    assert len(overall_lines[0].get_ydata()) == 2
    plt.close(fig)


def test_tuple_levels_are_single_labels_in_tables_and_plots():
    data = _stacked()
    data["sugar"] = data.sugar.map({"high": ("high", 0), "low": ("low", 1)})
    result = _fit_ols(data, reference_level=("low", 1))
    assert result.level_att_event_time().level.unique().tolist() == [
        ("high", 0),
        ("low", 1),
    ]
    fig, axes = result.plot()
    assert axes[1].get_legend_handles_labels()[1] == ["('high', 0) - ('low', 1)"]
    plt.close(fig)


def test_plot_values_match_tables():
    result = _fit_ols(_stacked(), reference_level="low")
    fig, axes = result.plot()
    level_table = result.level_att_event_time()
    level_table = level_table.loc[level_table["identified"]]
    plotted_levels = []
    for line in axes[0].get_lines():
        if line.get_label().startswith("_"):
            continue
        plotted_levels.append(line.get_ydata())
        match = level_table.loc[level_table["level"] == line.get_label(), "att"]
        np.testing.assert_allclose(line.get_ydata(), match.to_numpy())
    assert plotted_levels
    contrast = result.contrast_att_event_time()
    for line in axes[1].get_lines():
        if line.get_label().startswith("_"):
            continue
        np.testing.assert_allclose(line.get_ydata(), contrast["att"].to_numpy())
        assert line.get_label() == "high - low"
    overall = result.contrast_att_overall()
    overall_line = [
        line for line in axes[2].get_lines() if not line.get_label().startswith("_")
    ]
    np.testing.assert_allclose(overall_line[0].get_ydata(), overall["att"].to_numpy())
    assert axes[0].get_title() == "Event-time ATT by level"
    assert axes[1].get_title() == "Event-time contrast"
    assert axes[2].get_title() == "Overall post-treatment contrast"
    plt.close(fig)


def _bayesian_ddd(data, model):
    return cp.StaggeredDifferenceInDifferencesInDifferences(
        data,
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        level_variable_name="sugar",
        treatment_time_variable_name="treatment_time",
        model=model,
        reference_level="low",
    )


@pytest.mark.correctness
def test_seeded_symmetric_levels_reproduce_without_cancelling_uncertainty():
    """Disjoint copies of one panel have equal posteriors but independent samples."""
    high = _panel(effect=2.0, sugar="high", unit_offset=0, seed=1)
    data = pd.concat(
        [high, high.assign(sugar="low", unit=high.unit + 100)], ignore_index=True
    )
    settings = {
        "random_seed": 17,
        "chains": 1,
        "tune": 500,
        "draws": 1200,
        "progressbar": False,
        "compute_convergence_checks": False,
    }
    model = cp.pymc_models.LinearRegression(sample_kwargs=settings.copy())
    first = _bayesian_ddd(data, model).fit()
    repeat = _bayesian_ddd(data, model).fit()
    assert model.sample_kwargs == settings
    assert model.prior_sample_kwargs["random_seed"] == 17
    for level, experiment in first.experiments.items():
        other = repeat.experiments[level]
        assert (
            experiment.model.sample_kwargs["random_seed"]
            != experiment.model.prior_sample_kwargs["random_seed"]
        )
        xr.testing.assert_identical(
            experiment.att_overall_draws(group="prior"),
            other.att_overall_draws(group="prior"),
        )
        xr.testing.assert_identical(
            experiment.att_event_time_draws(), other.att_event_time_draws()
        )
        xr.testing.assert_identical(
            experiment.att_overall_draws(), other.att_overall_draws()
        )

    a, b = [e.att_overall_draws().values.ravel() for e in first.experiments.values()]
    assert not np.array_equal(a, b)
    difference = a - b
    assert difference.var() > 0
    # Allow Monte Carlo error in the covariance of the two sampled chains.
    assert difference.var() == pytest.approx(a.var() + b.var(), rel=0.2)
    row = first.contrast_att_overall().iloc[0]
    assert row.att == pytest.approx(difference.mean())
    assert row.att_upper > row.att_lower


def test_child_streams_respect_each_seed_without_advancing_the_template():
    data = _stacked()
    rng = np.random.default_rng(17)

    def seeds(prior_seed, posterior_seed=rng):
        model = cp.pymc_models.LinearRegression(
            sample_kwargs={"random_seed": posterior_seed, "chains": 2},
            prior_sample_kwargs={"random_seed": prior_seed, "draws": 25},
        )
        children = _bayesian_ddd(data, model).experiments
        assert model.sample_kwargs == {"random_seed": posterior_seed, "chains": 2}
        assert model.prior_sample_kwargs == {"random_seed": prior_seed, "draws": 25}
        assert all(
            e.model.prior_sample_kwargs["draws"] == 25 for e in children.values()
        )
        return (
            [e.model.sample_kwargs["random_seed"] for e in children.values()],
            [e.model.prior_sample_kwargs["random_seed"] for e in children.values()],
        )

    posterior, prior = seeds(23)
    assert len(set(posterior)) == len(set(prior)) == 2
    assert seeds(23) == (posterior, prior)
    other_posterior, same_prior = seeds(23, posterior_seed=19)
    assert other_posterior != posterior
    assert same_prior == prior
    legacy = np.random.RandomState(42)
    same_posterior, other_prior = seeds(legacy)
    assert same_posterior == posterior
    assert other_prior != prior
    assert len(set(other_prior)) == 2
    assert legacy.random() == np.random.RandomState(42).random()
    assert rng.bit_generator.seed_seq.n_children_spawned == 0
    assert rng.random() == np.random.default_rng(17).random()


@pytest.mark.integration
def test_bayesian_draw_means_match_base_estimates():
    data = _stacked()
    data["time"] = data.time / 2
    data["treatment_time"] = data.treatment_time / 2
    model = cp.pymc_models.LinearRegression(sample_kwargs=LIGHT_SAMPLE)
    result = _bayesian_ddd(data, model).fit()
    for experiment in result.experiments.values():
        draws = experiment.att_event_time_draws()
        assert isinstance(draws, xr.DataArray)
        assert draws.dims == ("chain", "draw", "event_time")
        identified = experiment.result.att_event_time
        identified = identified.loc[identified["identified"]]
        np.testing.assert_array_equal(draws.event_time, np.arange(-2, 2, 0.5))
        means = draws.mean(("chain", "draw")).values
        np.testing.assert_allclose(means, identified["att"].to_numpy())
        overall = experiment.att_overall_draws()
        post = identified.loc[identified["event_time"] >= 0, "att"]
        assert float(overall.mean()) == pytest.approx(float(post.mean()))

    high = result.experiments["high"].att_event_time_draws()
    low = result.experiments["low"].att_event_time_draws()
    shared = sorted(
        set(high.coords["event_time"].values.tolist())
        & set(low.coords["event_time"].values.tolist())
    )
    hand = result.contrast_draws(
        high.sel(event_time=shared).values,
        low.sel(event_time=shared).values,
    )
    table = result.contrast_att_event_time()
    np.testing.assert_array_equal(table["event_time"], shared)
    np.testing.assert_allclose(table["att"].to_numpy(), hand.mean(axis=(0, 1)))
    assert table["att_lower"].notna().all()
    assert (table["att_upper"] >= table["att_lower"]).all()
    # The interval is not the difference of the subgroup endpoints.
    high_table = result.experiments["high"].result.att_event_time
    low_table = result.experiments["low"].result.att_event_time
    high_row = high_table.set_index("event_time").loc[shared]
    low_row = low_table.set_index("event_time").loc[shared]
    endpoint_gap = high_row["att_upper"].to_numpy() - low_row["att_upper"].to_numpy()
    assert not np.allclose(table["att_upper"].to_numpy(), endpoint_gap)


def test_constructor_rejects_invalid_contrast_requests():
    data = _stacked()
    with pytest.raises(cp.DataException, match="not both and not neither"):
        _fit_ols(data)
    with pytest.raises(cp.DataException, match="not in sugar"):
        _fit_ols(data, reference_level="missing")
    with pytest.raises(cp.DataException, match="at least one"):
        _fit_ols(data, contrasts=[])
    with pytest.raises(cp.DataException, match="ordered pair"):
        _fit_ols(data, contrasts=[("high",)])
    with pytest.raises(cp.DataException, match="not in sugar"):
        _fit_ols(data, contrasts=[("high", "missing")])


def test_constructor_rejects_bad_panels():
    data = _stacked()
    missing = data.drop(columns=["sugar"])
    with pytest.raises(cp.DataException, match="Missing required columns"):
        _fit_ols(missing, reference_level="low")
    blank = data.copy()
    blank.loc[0, "sugar"] = np.nan
    with pytest.raises(cp.DataException, match="missing levels"):
        _fit_ols(blank, reference_level="low")
    shared = data.copy()
    shared.loc[shared["sugar"] == "low", "unit"] = shared.loc[
        shared["sugar"] == "high", "unit"
    ].to_numpy()
    with pytest.raises(cp.DataException, match="more than one"):
        _fit_ols(shared, reference_level="low")


def test_shape_mismatch_and_empty_plots():
    with pytest.raises(cp.DataException, match="share a shape"):
        cp.StaggeredDifferenceInDifferencesInDifferences.contrast_draws(
            np.array([1.0, 2.0]),
            np.array([1.0]),
        )
    result = _fit_ols(_stacked(), reference_level="low")
    result.contrast_att_event_time = lambda **kwargs: pd.DataFrame(
        columns=["level_a", "level_b", "event_time", "att"]
    )
    result.contrast_att_overall = lambda **kwargs: pd.DataFrame(
        columns=["level_a", "level_b", "att"]
    )
    fig, axes = result.plot()
    assert axes[1].texts[0].get_text() == "No shared identified event time"
    assert axes[2].texts[0].get_text() == "No overall contrast"
    plt.close(fig)


def test_labeled_draw_arrays_produce_intervals():
    result = _fit_ols(_stacked(), reference_level="low")
    draws = {
        "high": xr.DataArray(
            np.array([[[7.0, 9.0, 11.0], [8.0, 10.0, 12.0]]]),
            dims=("chain", "draw", "event_time"),
            coords={"event_time": [0, 1, 2]},
        ),
        "low": xr.DataArray(
            np.array([[[5.0, 3.0, 1.0], [4.0, 2.0, 0.0]]]),
            dims=("chain", "draw", "event_time"),
            coords={"event_time": [0, 1, 2]},
        ),
    }
    overall = {
        "high": xr.DataArray(np.array([[7.0, 9.0, 11.0]]), dims=("chain", "draw")),
        "low": xr.DataArray(np.array([[5.0, 3.0, 1.0]]), dims=("chain", "draw")),
    }
    for level, experiment in result.experiments.items():
        experiment.att_event_time_draws = lambda level=level: draws[level]
        experiment.att_overall_draws = lambda level=level: overall[level]
    table = result.contrast_att_event_time()
    np.testing.assert_allclose(table["att"].to_numpy(), [3.0, 7.0, 11.0])
    assert {"att_lower", "att_upper"} <= set(table.columns)
    overall_table = result.contrast_att_overall()
    np.testing.assert_allclose(overall_table["att"].to_numpy(), [6.0])
    level_table = result.level_att_event_time()
    level_table["att_lower"] = level_table["att"] - 0.1
    level_table["att_upper"] = level_table["att"] + 0.1
    result.level_att_event_time = lambda: level_table
    # A skewed posterior can put the mean outside its highest-density interval.
    table.loc[0, ["att_lower", "att_upper"]] = [1.0, 2.0]
    result.contrast_att_event_time = lambda **kwargs: table
    fig, axes = result.plot()
    line = next(line for line in axes[1].lines if line.get_label() == "high - low")
    np.testing.assert_allclose(line.get_ydata(), [3.0, 7.0, 11.0])
    np.testing.assert_allclose(
        axes[1].collections[0].get_segments()[0][:, 1], [1.0, 2.0]
    )
    assert axes[0].containers
    assert axes[2].containers
    plt.close(fig)


def test_one_level_and_default_model_are_rejected_or_accepted():
    data = _stacked()
    one_level = data.loc[data["sugar"] == "high"]
    with pytest.raises(cp.DataException, match="at least two"):
        cp.StaggeredDifferenceInDifferencesInDifferences(
            one_level,
            formula="y ~ 1 + C(unit) + C(time)",
            unit_variable_name="unit",
            time_variable_name="time",
            level_variable_name="sugar",
            treatment_time_variable_name="treatment_time",
            reference_level="high",
        )
    built = cp.StaggeredDifferenceInDifferencesInDifferences(
        data,
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        level_variable_name="sugar",
        treatment_time_variable_name="treatment_time",
        reference_level="low",
    )
    assert set(built.experiments) == {"high", "low"}


def test_overall_contrast_skips_a_side_without_post_treatment():
    result = _fit_ols(_stacked(), reference_level="low")
    high = result.experiments["high"]
    table = high.result.att_event_time.copy()
    table.loc[table["event_time"] >= 0, "identified"] = False
    object.__setattr__(high.result, "att_event_time", table)
    with pytest.raises(cp.DataException, match="No identified post-treatment"):
        high.att_overall_draws()
    high.att_overall_draws = lambda: (_ for _ in ()).throw(
        cp.DataException("No identified post-treatment event time to average.")
    )
    assert result.contrast_att_overall().empty
    high.att_overall_draws = lambda: pd.Series([1.0], name="att")
    with pytest.raises(cp.DataException, match="Cannot subtract"):
        result.contrast_att_overall()
    high.att_overall_draws = lambda: 1.0
    result.experiments["low"].att_overall_draws = lambda: 1.0
    high.att_event_time_draws = lambda: object()
    result.experiments["low"].att_event_time_draws = lambda: object()
    assert result.contrast_att_event_time().empty
    level_table = result.level_att_event_time()
    level_table["identified"] = True
    result.level_att_event_time = lambda: level_table
    fig, axes = result.plot()
    assert axes[0].get_title() == "Event-time ATT by level"
    plt.close(fig)
