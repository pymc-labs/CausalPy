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
"""Posterior figures can be saved for every ``kind`` (issue #1462)."""

import io

import matplotlib.pyplot as plt
import pandas as pd
import pytest

import causalpy as cp
from causalpy.data.simulate_data import generate_piecewise_its_data
from causalpy.experiments.interactive_fixed_effects import (
    InteractiveFixedEffectsSyntheticControl,
)
from causalpy.tests.conftest import setup_regression_kink_data

SAMPLE_KWARGS = {
    "chains": 1,
    "cores": 1,
    "draws": 10,
    "progressbar": False,
    "random_seed": 42,
    "tune": 10,
}


def _its(request):
    return cp.InterruptedTimeSeries(
        request.getfixturevalue("its_data"),
        treatment_time=pd.to_datetime("2017-01-01"),
        formula="y ~ 1 + t + C(month)",
        model=cp.pymc_models.LinearRegression(sample_kwargs=SAMPLE_KWARGS),
    ).fit()


def _piecewise_its(request):
    df, _ = generate_piecewise_its_data(N=40, interruption_times=[20], seed=42)
    return cp.PiecewiseITS(
        df,
        formula="y ~ 1 + t + step(t, 20) + ramp(t, 20)",
        model=cp.pymc_models.LinearRegression(sample_kwargs=SAMPLE_KWARGS),
    ).fit()


def _did(request):
    df = request.getfixturevalue("did_data")
    # A second post period, so the counterfactual is drawn as a line with its own legend entry.
    df = pd.concat([df, df[df["t"] == 1].assign(t=2)], ignore_index=True)
    return cp.DifferenceInDifferences(
        df,
        formula="y ~ 1 + group * post_treatment",
        time_variable_name="t",
        group_variable_name="group",
        model=cp.pymc_models.LinearRegression(sample_kwargs=SAMPLE_KWARGS),
    ).fit()


def _prepostnegd(request):
    return cp.PrePostNEGD(
        request.getfixturevalue("anova1_data"),
        formula="post ~ 1 + C(group) + pre",
        group_variable_name="group",
        pretreatment_variable_name="pre",
        model=cp.pymc_models.LinearRegression(sample_kwargs=SAMPLE_KWARGS),
    ).fit()


def _regression_kink(request):
    kink = 0.5
    return cp.RegressionKink(
        setup_regression_kink_data(kink),
        formula=f"y ~ 1 + x + I((x-{kink})*treated)",
        kink_point=kink,
        model=cp.pymc_models.LinearRegression(sample_kwargs=SAMPLE_KWARGS),
    ).fit()


def _synthetic_control(request):
    return cp.SyntheticControl(
        request.getfixturevalue("sc_data"),
        70,
        control_units=["a", "b", "c", "d", "e", "f", "g"],
        treated_units=["actual"],
        model=cp.pymc_models.WeightedSumFitter(sample_kwargs=SAMPLE_KWARGS),
    ).fit()


def _synthetic_did(request):
    return cp.SyntheticDifferenceInDifferences(
        request.getfixturevalue("sc_data"),
        70,
        control_units=["a", "b", "c", "d", "e", "f", "g"],
        treated_units=["actual"],
        model=cp.pymc_models.SyntheticDifferenceInDifferencesWeightFitter(
            sample_kwargs=SAMPLE_KWARGS
        ),
    ).fit()


def _interactive_fixed_effects(request):
    return InteractiveFixedEffectsSyntheticControl(
        request.getfixturevalue("sc_data"),
        70,
        ["a", "b", "c", "d", "e", "f", "g"],
        ["actual"],
        max_factors=2,
    ).fit(**SAMPLE_KWARGS)


@pytest.fixture(
    scope="module",
    params=[
        _its,
        _piecewise_its,
        _did,
        _prepostnegd,
        _regression_kink,
        _synthetic_control,
        _synthetic_did,
        _interactive_fixed_effects,
    ],
    ids=lambda fit: fit.__name__.lstrip("_"),
)
def fitted_experiment(request, mock_pymc_sample):
    """Fit each experiment once and reuse it for every ``kind``."""
    return request.param(request)


@pytest.mark.integration
@pytest.mark.parametrize("kind", ["ribbon", "histogram", "spaghetti"])
def test_posterior_figure_saves_for_every_kind(fitted_experiment, kind):
    """Legend handles are only resolved at draw time, so the figure is saved."""
    fig, _ = fitted_experiment.plot(kind=kind, show=False)
    try:
        fig.savefig(io.BytesIO(), format="png")
    finally:
        plt.close(fig)
