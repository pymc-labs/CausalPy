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
"""Closed-form PrePostNEGD coefficient recovery. No MCMC, no OLS backend."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from matplotlib.collections import PathCollection

import causalpy as cp
from causalpy.pymc_models import PyMCModel


class _ClosedFormCoefficientModel(PyMCModel):
    """Solve the experiment's design with least squares and skip NUTS.

    ``predict`` is unused by the coefficient assertion. It returns a zero
    predictive tree so scenario bookkeeping in ``fit`` can finish.
    """

    def __init__(self) -> None:
        super().__init__()
        self.supports_prior_predictive = False

    def build(self, X, y, coords=None):  # noqa: ARG002
        self._X = X
        self._y = y
        self._built = True

    def sample_posterior(self, **kwargs):  # noqa: ARG002
        design = np.asarray(self._X.values, dtype=float)
        outcome = np.asarray(self._y.values, dtype=float).reshape(-1)
        beta = np.linalg.lstsq(design, outcome, rcond=None)[0]
        labels = [str(name) for name in self._X.coords["coeffs"].values]
        posterior = xr.Dataset(
            {
                "beta": xr.DataArray(
                    beta.reshape(1, 1, -1),
                    dims=["chain", "draw", "coeffs"],
                    coords={"coeffs": labels},
                )
            }
        )
        self.idata = xr.DataTree.from_dict({"posterior": posterior})
        return self.idata

    def predict(self, X, coords=None, out_of_sample=False, group="posterior"):  # noqa: ARG002
        n_obs = np.asarray(X).shape[0]
        mu = xr.DataArray(
            np.zeros((1, 1, n_obs, 1)),
            dims=["chain", "draw", "obs_ind", "treated_units"],
            coords={
                "obs_ind": np.arange(n_obs),
                "treated_units": ["unit_0"],
            },
        )
        return xr.DataTree.from_dict({"posterior_predictive": xr.Dataset({"mu": mu})})

    def score(self, X, y, coords=None):  # noqa: ARG002
        return pd.Series({"r2": 0.0, "r2_std": 0.0})


def test_prepostnegd_recovers_planted_group_shift(mock_pymc_sample):
    """The reported coefficient is the planted group shift, not the raw contrast.

    ``post = 1.5 + 4 * group + 0.7 * pre``. Group 1 also has higher pre-period
    values, so the raw post-period mean difference is 6.1. A zero effect, a
    swapped group column, or that raw contrast must fail.
    """
    del mock_pymc_sample
    frame = pd.DataFrame(
        {
            "group": [0, 0, 0, 1, 1, 1],
            "pre": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            "post": [1.5, 2.2, 2.9, 7.6, 8.3, 9.0],
        }
    )
    raw_contrast = float(
        frame.loc[frame["group"] == 1, "post"].mean()
        - frame.loc[frame["group"] == 0, "post"].mean()
    )
    assert raw_contrast == pytest.approx(6.1)
    hand_design = np.column_stack(
        [np.ones(len(frame)), frame["group"].to_numpy(), frame["pre"].to_numpy()]
    )
    hand_beta = np.linalg.lstsq(hand_design, frame["post"].to_numpy(), rcond=None)[0]
    np.testing.assert_allclose(hand_beta, [1.5, 4.0, 0.7])

    experiment = cp.PrePostNEGD(
        frame,
        formula="post ~ 1 + C(group) + pre",
        group_variable_name="group",
        pretreatment_variable_name="pre",
        model=_ClosedFormCoefficientModel(),
    )
    experiment.fit()

    impact = float(np.asarray(experiment.result.causal_impact).reshape(-1)[0])
    assert impact == pytest.approx(4.0)
    assert impact != pytest.approx(raw_contrast)
    assert impact != pytest.approx(0.0)


def _scatter_collections(ax):
    """Observed-data scatters, not posterior band polygons."""
    return [
        collection
        for collection in ax.collections
        if isinstance(collection, PathCollection) and len(collection.get_offsets())
    ]


def _assert_scatters_columns(ax, frame, x_name, y_name, hue_name):
    """Scatter offsets are the named columns, colored by the named group."""
    collections = _scatter_collections(ax)
    assert len(collections) == 1
    collection = collections[0]
    offsets = np.asarray(collection.get_offsets())
    colors = np.asarray(collection.get_facecolors())
    assert len(offsets) == len(frame)
    assert len(colors) == len(frame)
    color_by_level = {}
    unmatched = set(range(len(frame)))
    for point, color in zip(offsets, colors, strict=True):
        hits = [
            index
            for index in unmatched
            if np.isclose(frame.iloc[index][x_name], point[0])
            and np.isclose(frame.iloc[index][y_name], point[1])
        ]
        assert hits, f"({point[0]}, {point[1]}) is not a {x_name}/{y_name} row"
        level = frame.iloc[hits[0]][hue_name]
        previous = color_by_level.setdefault(level, color)
        assert np.allclose(previous, color)
        unmatched.remove(hits[0])
    assert not unmatched
    assert len(color_by_level) == frame[hue_name].nunique()
    rounded = {tuple(np.round(color, 5)) for color in color_by_level.values()}
    assert len(rounded) == len(color_by_level)


def _plot_both_groups(experiment, frame, x_name, y_name, hue_name):
    fig, axes = experiment.plot(show=False)
    _assert_scatters_columns(axes[0], frame, x_name, y_name, hue_name)
    plt.close(fig)

    experiment.model.supports_prior_predictive = True
    experiment._assign_bundle("prior", experiment.result)
    fig, axes = experiment.plot(group="prior", show=False)
    _assert_scatters_columns(axes[0], frame, x_name, y_name, hue_name)
    plt.close(fig)


def test_prepostnegd_plot_uses_named_columns(mock_pymc_sample):
    """Plot scatters the constructor's columns, not hardcoded pre/post/group.

    ``outcome = 1 + 3 * arm + 0.5 * baseline``. A plot that still looks up
    ``pre`` raises before any point is drawn. Swapping the group column into
    the outcome axis, or collapsing both arms into one scatter, fails the
    collection check. The treatment coefficient stays the planted shift.
    """
    del mock_pymc_sample
    frame = pd.DataFrame(
        {
            "baseline": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            "arm": [0, 0, 0, 1, 1, 1],
            "outcome": [1.0, 1.5, 2.0, 5.5, 6.0, 6.5],
        }
    )
    experiment = cp.PrePostNEGD(
        frame,
        formula="outcome ~ 1 + C(arm) + baseline",
        group_variable_name="arm",
        pretreatment_variable_name="baseline",
        model=_ClosedFormCoefficientModel(),
    ).fit()
    impact = float(np.asarray(experiment.result.causal_impact).reshape(-1)[0])
    assert impact == pytest.approx(3.0)
    assert experiment._get_treatment_effect_coeff() == "C(arm)[T.1]"
    _plot_both_groups(experiment, frame, "baseline", "outcome", "arm")


@pytest.mark.parametrize(
    ("outcome", "outcome_scale"), [("post", 1), ('Q("post")', 1), ("I(2 * post)", 2)]
)
def test_prepostnegd_plot_default_column_names(
    mock_pymc_sample, outcome, outcome_scale
):
    """Both plots draw the observed outcomes on the formula's response scale."""
    del mock_pymc_sample
    frame = pd.DataFrame(
        {
            "group": [0, 0, 0, 1, 1, 1],
            "pre": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            "post": [1.5, 2.2, 2.9, 7.6, 8.3, 9.0],
        }
    )
    experiment = cp.PrePostNEGD(
        frame,
        formula=f"{outcome} ~ 1 + C(group) + pre",
        group_variable_name="group",
        pretreatment_variable_name="pre",
        model=_ClosedFormCoefficientModel(),
    ).fit()
    expected = frame.assign(post=frame["post"] * outcome_scale)
    _plot_both_groups(experiment, expected, "pre", "post", "group")
