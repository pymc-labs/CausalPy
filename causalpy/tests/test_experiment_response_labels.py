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
"""Outcome plots and exports identify the distribution they display."""

import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt

import causalpy as cp
from causalpy.data.simulate_data import generate_staggered_did_data


@pytest.fixture
def small_bayesian_model(mock_pymc_sample):
    return cp.pymc_models.LinearRegression(
        sample_kwargs={
            "draws": 8,
            "tune": 8,
            "chains": 2,
            "cores": 1,
            "random_seed": 31,
        },
        prior_sample_kwargs={"draws": 8, "random_seed": 31},
    )


@pytest.mark.parametrize("method", ["did", "prepost", "piecewise", "kink"])
def test_predictive_posterior_legends_draw_in_non_ribbon_modes(
    method, small_bayesian_model, did_data, anova1_data
):
    """Histogram and spaghetti legends contain valid artists for each outcome."""
    if method == "did":
        experiment = cp.DifferenceInDifferences(
            did_data,
            formula="y ~ group * post_treatment",
            time_variable_name="t",
            group_variable_name="group",
            model=small_bayesian_model,
        )
    elif method == "prepost":
        experiment = cp.PrePostNEGD(
            anova1_data,
            formula="post ~ C(group) + pre",
            group_variable_name="group",
            pretreatment_variable_name="pre",
            model=small_bayesian_model,
        )
    elif method == "piecewise":
        experiment = cp.PiecewiseITS(
            pd.DataFrame({"t": range(8), "y": [1, 2, 1, 2, 5, 4, 5, 4]}),
            formula="y ~ 1 + step(t, 4)",
            model=small_bayesian_model,
        )
    else:
        x = np.linspace(-1, 1, 20)
        experiment = cp.RegressionKink(
            pd.DataFrame({"x": x, "treated": x >= 0, "y": x + np.maximum(x, 0)}),
            formula="y ~ x + I(x * treated)",
            kink_point=0,
            model=small_bayesian_model,
        )
    experiment.fit()
    for kind in ("histogram", "spaghetti"):
        fig, axes = experiment.plot(
            kind=kind,
            response_type="prediction",
            show_response_annotation=True,
            show=False,
        )
        try:
            fig.canvas.draw()
            outcome_axis = axes if method in ("did", "kink") else axes[0]
            assert outcome_axis.get_legend().get_texts()
            assert "posterior predictive outcome" in fig.texts[0].get_text()
        finally:
            plt.close(fig)


def test_piecewise_predictive_export_preserves_expected_structural_effect(
    small_bayesian_model,
):
    experiment = cp.PiecewiseITS(
        pd.DataFrame({"t": range(8), "y": [1, 2, 1, 2, 5, 4, 5, 4]}),
        formula="y ~ 1 + step(t, 4)",
        model=small_bayesian_model,
    ).fit()
    expected = experiment.get_plot_data(group="prior", hdi_prob=0.5)
    predictive = experiment.get_plot_data(
        group="prior", hdi_prob=0.5, response_type="prediction"
    )
    assert expected.attrs["quantity"] == "expected outcome"
    assert predictive.attrs == {
        "response_type": "prediction",
        "group": "prior",
        "quantity": "predictive outcome",
        "effect_quantity": "expected structural contrast",
        "interval_kind": "hdi",
        "interval_probability": 0.5,
    }
    effect_columns = ["effect", "cumulative_effect", "effect_hdi_lower_50"]
    np.testing.assert_array_equal(predictive[effect_columns], expected[effect_columns])


def test_panel_predictive_views_label_within_transformed_response(small_bayesian_model):
    data = pd.DataFrame(
        {
            "unit": np.repeat(["a", "b"], 5),
            "t": list(range(5)) * 2,
            "x": np.linspace(-1, 1, 10) ** 2,
            "y": [1, 2, 1, 2, 1, 7, 8, 7, 8, 7],
        }
    )
    experiment = cp.PanelRegression(
        data,
        formula="y ~ 0 + x",
        unit_fe_variable="unit",
        time_fe_variable="t",
        fe_method="demeaned",
        model=small_bayesian_model,
    ).fit()
    frame = experiment.get_plot_data(response_type="prediction")
    assert frame.attrs == {
        "response_type": "prediction",
        "group": "posterior",
        "quantity": "predictive outcome",
        "outcome_scale": "within-transformed",
        "interval_kind": "eti",
        "interval_probability": 0.95,
    }
    assert frame.groupby("unit").y_actual.mean().to_numpy() == pytest.approx([0, 0])
    fig, axes = experiment.plot_trajectories(
        interval_type="predictive", hdi_prob=0.5, units=["a"]
    )
    try:
        fig.canvas.draw()
        assert "within-transformed" in axes[0].get_ylabel()
        assert "50% HDI (posterior predictive outcome)" in [
            text.get_text() for text in axes[0].get_legend().get_texts()
        ]
    finally:
        plt.close(fig)


@pytest.mark.parametrize("response_type", ["expectation", "prediction"])
def test_panel_single_bayesian_draw_retains_equal_export_bounds(
    small_bayesian_model, response_type
):
    small_bayesian_model.sample_kwargs.update(draws=1, chains=1)
    experiment = cp.PanelRegression(
        pd.DataFrame(
            {
                "unit": np.repeat(["a", "b"], 4),
                "t": list(range(4)) * 2,
                "y": np.arange(8, dtype=float),
            }
        ),
        formula="y ~ t + C(unit)",
        unit_fe_variable="unit",
        time_fe_variable="t",
        model=small_bayesian_model,
    ).fit()
    posterior = experiment.model.idata.posterior
    assert posterior.sizes["chain"] == posterior.sizes["draw"] == 1
    frame = experiment.get_plot_data(response_type=response_type)
    np.testing.assert_array_equal(frame.y_fitted, frame.y_fitted_lower)
    np.testing.assert_array_equal(frame.y_fitted, frame.y_fitted_upper)


@pytest.fixture
def staggered_experiment(small_bayesian_model):
    return cp.StaggeredDifferenceInDifferences(
        generate_staggered_did_data(
            n_units=6, n_time_periods=6, treatment_cohorts={3: 2}, seed=42
        ),
        formula="y ~ C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treated_variable_name="treated",
        treatment_time_variable_name="treatment_time",
        model=small_bayesian_model,
    ).fit()


def test_staggered_expected_plot_export_labels_recomputed_equal_tailed_bounds(
    staggered_experiment,
):
    experiment = staggered_experiment
    frame = experiment.get_plot_data(hdi_prob=0.5)
    assert frame.attrs == {
        "response_type": "expectation",
        "group": "posterior",
        "quantity": "expected difference",
        "interval_kind": "eti",
        "interval_probability": 0.5,
    }
    predictions = experiment.result.y_pred.isel(treated_units=0)
    first_treated = experiment.data.event_time.to_numpy() == 0
    first_period_differences = (
        experiment.data.y.to_numpy()[first_treated]
        - predictions.to_numpy()[..., first_treated]
    ).mean(axis=-1)
    row = frame.loc[frame.event_time == 0].iloc[0]
    np.testing.assert_allclose(
        [row.att_lower, row.att_upper],
        np.percentile(first_period_differences, [25, 75]),
    )


def test_staggered_predictive_legend_keeps_fractional_interval_probability(
    staggered_experiment,
):
    fig, axes = staggered_experiment.plot(
        response_type="prediction", hdi_prob=0.945, show=False
    )
    try:
        labels = [text.get_text() for text in axes[0].get_legend().get_texts()]
        assert "Predictive difference estimate (94.5% ETI)" in labels
        assert "94.5% ETI" in fig.texts[0].get_text()
    finally:
        plt.close(fig)
