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
"""Protect fitted uncertainty study targets and integration with public forecasts."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from scripts.impact_uncertainty.fitted_study import (
    CASES,
    HORIZON,
    Simulation,
    forecast_interval,
    ratio,
    replicate,
    score,
    simulate,
    summarize,
)


def _draws(paths: np.ndarray) -> xr.DataArray:
    return xr.DataArray(paths[None, ...], dims=["chain", "draw", "obs_ind"])


def test_total_forecast_interval_preserves_trajectory_dependence():
    """Identical daily marginals can imply very different intervals for totals."""
    deviations = np.linspace(-1, 1, 401)
    coherent = _draws(np.column_stack([deviations, deviations]))
    broken = _draws(np.column_stack([deviations, deviations[::-1]]))

    np.testing.assert_allclose(
        forecast_interval(coherent, "last day"),
        forecast_interval(broken, "last day"),
        atol=0.015,  # HDI endpoints can tie on the perfectly uniform sample.
    )
    _, lower, upper = forecast_interval(coherent, "total")
    assert upper - lower == pytest.approx(3.8, abs=0.015)
    np.testing.assert_allclose(
        forecast_interval(broken, "total"), [0, 0, 0], atol=1e-12
    )


def test_scoring_checks_the_matching_baseline_and_keeps_selection_fixed():
    """A narrow band for a known mean does not cover a future observation."""
    shared = np.repeat([[10.0], [11.5], [13.0]], HORIZON, axis=1)
    independent = np.repeat([[13.0], [11.4], [11.7]], HORIZON, axis=1)
    simulation = Simulation(
        pd.DataFrame(),
        np.full(HORIZON, 10.0),
        shared,
        independent,
        np.array([False, True, True]),
    )
    outcome_draws = np.repeat(np.linspace(8, 12, 401)[:, None], HORIZON, axis=1)
    forecasts = xr.Dataset(
        {
            "mu": _draws(np.full_like(outcome_draws, 10)).expand_dims(
                treated_units=[0]
            ),
            "y_hat": _draws(outcome_draws).expand_dims(treated_units=[0]),
        }
    )
    mean = score(simulation, forecasts, "last day", "mean")
    realised = score(simulation, forecasts, "last day", "outcome")

    assert mean["own_coverage"] == (3, 3)
    assert mean["shared_coverage"] == (1, 3)
    assert realised["own_coverage"] == (2, 3)
    assert realised["selected_shared_coverage"] == (1, 2)
    assert realised["selected_independent_coverage"] == (2, 2)
    assert realised["null_positive"] == (1, 3)
    assert realised["shift_positive"] == (2, 3)


def test_ratio_mcse_counts_independent_refits():
    """Replicating futures inside a fit cannot create more independent histories."""
    rate, mcse = ratio([(1, 2), (3, 4)])
    assert rate == pytest.approx(2 / 3)
    assert mcse == pytest.approx(1 / 9)
    assert ratio([(100, 200), (300, 400)]) == pytest.approx((rate, mcse))


def test_sampling_more_futures_preserves_the_history_and_existing_paths():
    """The future count cannot change the pre-period or the paired future draws."""
    case = CASES[0]
    small = simulate(case, np.random.SeedSequence(371), futures=3)
    large = simulate(case, np.random.SeedSequence(371), futures=10)

    pd.testing.assert_frame_equal(small.data, large.data)
    np.testing.assert_array_equal(small.shared_outcome, large.shared_outcome[:3])
    np.testing.assert_array_equal(
        small.independent_outcome, large.independent_outcome[:3]
    )
    np.testing.assert_array_equal(small.selected, large.selected[:3])


def test_summary_reports_empty_diagnostics_passing_group():
    """A failed case remains visible without assigning it a coverage estimate."""
    rows = pd.DataFrame(
        [
            {
                "case": "ITS short",
                "scale": "total",
                "band": "outcome",
                "passed": False,
                "width": 12.0,
                "own_coverage": (10, 10),
                "selected_shared_coverage": (0, 2),
            }
        ]
    )
    eligible = summarize(rows, eligible_only=True).iloc[0]
    all_fits = summarize(rows, eligible_only=False).iloc[0]

    assert eligible["histories"] == all_fits["histories"] == 1
    assert eligible["eligible"] == all_fits["eligible"] == 0
    assert eligible["selected_futures"] == 0
    assert np.isnan(eligible["own_coverage"])
    assert all_fits["own_coverage"] == 1.0


@pytest.mark.nightly
@pytest.mark.correctness
@pytest.mark.parametrize("case_name", ["ITS long", "SC long"])
def test_public_fitted_counterfactual_outputs_match_study_inputs(case_name):
    """Check real public forecasts and stored effect summaries on well-specified cases."""
    case = next(case for case in CASES if case.name == case_name)
    diagnostics, metrics = replicate((case, 0, 17291), futures=16)

    assert diagnostics["passed"], diagnostics
    totals = {row["band"]: row for row in metrics if row["scale"] == "total"}
    # The long-history design makes retained outcome noise practically distinguishable from parameter spread.
    assert totals["outcome"]["width"] > 1.4 * totals["mean"]["width"]
