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
import numpy as np
from sklearn.linear_model import LinearRegression as SklearnLinearRegression

import causalpy as cp
from causalpy.data.simulate_data import generate_staggered_did_data


def test_extended_did_ols_recovers_known_effect():
    df = generate_staggered_did_data(
        n_units=30,
        n_time_periods=12,
        treatment_cohorts={4: 10, 7: 10},
        treatment_effects={0: 2.0, 1: 2.5, 2: 3.0},
        sigma=0.1,
        seed=42,
    )
    exp = cp.ExtendedDifferenceInDifferences(
        df,
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treated_variable_name="treated",
        treatment_time_variable_name="treatment_time",
        model=SklearnLinearRegression(fit_intercept=False),
    ).fit()

    gt = exp.result.att_group_time
    et = exp.result.att_event_time

    assert exp.is_fitted
    assert gt["identified"].all()
    att_g4_t4 = gt.loc[(gt["cohort"] == 4) & (gt["time"] == 4), "att"].iloc[0]
    att_g7_t7 = gt.loc[(gt["cohort"] == 7) & (gt["time"] == 7), "att"].iloc[0]
    assert np.isclose(att_g4_t4, 2.0, atol=0.35)
    assert np.isclose(att_g7_t7, 2.0, atol=0.35)

    att_e0 = et.loc[et["event_time"] == 0, "att"].iloc[0]
    assert np.isclose(att_e0, 2.0, atol=0.35)

    summary = exp.effect_summary()
    assert summary.table is not None
    assert len(summary.text) > 0


def test_extended_did_pymc_runs_and_plots():
    df = generate_staggered_did_data(
        n_units=15,
        n_time_periods=8,
        treatment_cohorts={4: 5, 6: 5},
        sigma=0.2,
        seed=123,
    )
    exp = cp.ExtendedDifferenceInDifferences(
        df,
        formula="y ~ 1 + C(unit) + C(time)",
        unit_variable_name="unit",
        time_variable_name="time",
        treated_variable_name="treated",
        treatment_time_variable_name="treatment_time",
        model=cp.pymc_models.LinearRegression(
            sample_kwargs={
                "tune": 50,
                "draws": 50,
                "chains": 2,
                "progressbar": False,
                "random_seed": 42,
            }
        ),
    ).fit()

    assert exp.is_fitted
    assert {"att", "att_lower", "att_upper"}.issubset(exp.result.att_group_time.columns)
    assert {"att", "att_lower", "att_upper"}.issubset(exp.result.att_event_time.columns)

    fig, ax = exp.plot(show=False)
    assert fig is not None
    assert len(ax) == 1
