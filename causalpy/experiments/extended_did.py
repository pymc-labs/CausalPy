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
"""Extended Two-Way Fixed Effects (ETWFE) for Staggered Difference in Differences.

This module implements Wooldridge's (2021) Extended Two-Way Fixed Effects
estimator for staggered adoption designs by saturating the regression with
cohort-by-time interaction indicators.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd
import xarray as xr
from patsy import PatsyError
from sklearn.base import RegressorMixin

from causalpy._arviz_compat import hdi_bounds
from causalpy.constants import HDI_PROB
from causalpy.custom_exceptions import FormulaException
from causalpy.experiments._results import StaggeredDifferenceInDifferencesResult
from causalpy.experiments.model_adapter import build_coords
from causalpy.experiments.staggered_did import StaggeredDifferenceInDifferences
from causalpy.formula_utils import build_formula_matrices
from causalpy.input_data import DataFrameLike
from causalpy.plot_utils import has_posterior_draws
from causalpy.pymc_models import LinearRegression, PyMCModel


class ExtendedDifferenceInDifferences(StaggeredDifferenceInDifferences):
    """Wooldridge (2021) Extended Two-Way Fixed Effects (ETWFE) for staggered DiD.

    Unlike standard Two-Way Fixed Effects (TWFE), which suffers from negative
    weighting under heterogeneous treatment effects across cohorts and time,
    ETWFE saturates the regression with cohort-by-time interaction dummies
    :math:`\\mathbf{1}_{G_i = g} \\times \\mathbf{1}_{T = t}` for all treated
    cells (:math:`t \\ge g`), estimating cohort-time specific treatment
    effects :math:`\\tau_{g,t}` directly alongside unit and time fixed effects.

    Parameters
    ----------
    data : dataframe-like
        Panel data (unit x time observations) as any eager dataframe Narwhals
        supports, such as pandas, Polars, or PyArrow. Converted to pandas
        internally.
    formula : str
        A statistical model formula specifying baseline fixed effects and
        covariates, e.g. ``"y ~ 1 + C(unit) + C(time)"``. Cohort-by-time
        treatment interaction columns are appended automatically.
    unit_variable_name : str
        Name of the column identifying units.
    time_variable_name : str
        Name of the column identifying time periods.
    treated_variable_name : str, optional
        Name of the column indicating treatment status (0/1). Defaults to
        ``"treated"``.
    treatment_time_variable_name : str, optional
        Name of the column containing unit-level treatment time (:math:`G_i`).
        If None, treatment time is inferred from ``treated_variable_name``.
    never_treated_value : Any, optional
        Value indicating never-treated units in the treatment time column.
        Defaults to ``np.inf``.
    model : PyMCModel or RegressorMixin, optional
        A statistical model backend (Bayesian :class:`~causalpy.pymc_models.PyMCModel`
        or scikit-learn regressor). Defaults to
        :class:`~causalpy.pymc_models.LinearRegression`.
    event_window : tuple[int, int], optional
        Tuple ``(min_event_time, max_event_time)`` to restrict event-time
        aggregation. If None, uses all available event times.
    reference_event_time : int, optional
        Event-time index used as the reference baseline in event-study plots.
        Defaults to ``-1``.

    References
    ----------
    Wooldridge, J. M. (2021). Two-Way Fixed Effects, the Two-Way Mundlak
    Regression, and Difference-in-Differences Estimators. *Empirical Economics*.
    """

    supports_ols = True
    supports_bayes = True
    _default_model_class = LinearRegression

    def __init__(
        self,
        data: DataFrameLike,
        formula: str,
        unit_variable_name: str,
        time_variable_name: str,
        treated_variable_name: str = "treated",
        treatment_time_variable_name: str | None = None,
        never_treated_value: Any = np.inf,
        model: PyMCModel | RegressorMixin | None = None,
        event_window: tuple[int, int] | None = None,
        reference_event_time: int = -1,
    ) -> None:
        super().__init__(
            data=data,
            formula=formula,
            unit_variable_name=unit_variable_name,
            time_variable_name=time_variable_name,
            treated_variable_name=treated_variable_name,
            treatment_time_variable_name=treatment_time_variable_name,
            never_treated_value=never_treated_value,
            model=model,
            event_window=event_window,
            reference_event_time=reference_event_time,
        )
        self.expt_type = "Extended Difference in Differences"

    def _build_design_matrices(self) -> None:
        """Build baseline Patsy design matrix and append cohort-by-time interactions."""
        try:
            y, X = build_formula_matrices(self.formula, self.data)
        except PatsyError as err:
            raise FormulaException(f"Unable to evaluate formula: {err}") from err

        self._y_design_info = y.design_info
        self._x_design_info = X.design_info
        base_labels = list(X.design_info.column_names)
        self.outcome_variable_name = y.design_info.column_names[0]

        X_base = np.asarray(X, dtype=float)
        self.y_full = np.asarray(y, dtype=float)
        self._observed_outcome = pd.Series(self.y_full.ravel(), index=self.data.index)

        # Build saturated cohort x post-treatment-period interaction indicators
        self._interaction_map: dict[tuple[Any, Any], str] = {}
        interaction_cols: list[np.ndarray] = []
        interaction_labels: list[str] = []

        treated_df = self.data.loc[~self.data["_is_untreated"]]
        cell_pairs = (
            treated_df[["G", self.time_variable_name]]
            .drop_duplicates()
            .sort_values(["G", self.time_variable_name])
        )

        g_vals = self.data["G"].to_numpy()
        t_vals = self.data[self.time_variable_name].to_numpy()

        for cohort, period in zip(
            cell_pairs["G"], cell_pairs[self.time_variable_name], strict=True
        ):
            if not self._is_group_time_att_identified(cohort, period):
                continue
            col_label = f"etwfe_g{cohort}_t{period}"
            indicator = ((g_vals == cohort) & (t_vals == period)).astype(float)
            if indicator.sum() == 0:
                continue
            self._interaction_map[(cohort, period)] = col_label
            interaction_cols.append(indicator[:, None])
            interaction_labels.append(col_label)

        if interaction_cols:
            X_interactions = np.hstack(interaction_cols)
            self.X_full = np.hstack([X_base, X_interactions])
        else:
            self.X_full = X_base

        self.labels = base_labels + interaction_labels
        self._n_base_cols = len(base_labels)

        # Counterfactual matrix zeros out all post-treatment interaction indicators
        self.X_counterfactual = self.X_full.copy()
        if self._n_base_cols < self.X_counterfactual.shape[1]:
            self.X_counterfactual[:, self._n_base_cols :] = 0.0

        # Retain untreated slice attributes for base-class contract compatibility
        untreated_mask = np.asarray(self.data["_is_untreated"].values, dtype=bool)
        self.X_train = self.X_full[untreated_mask]
        self.y_train = self.y_full[untreated_mask]

    def _fit_inputs(self) -> tuple[xr.DataArray, xr.DataArray, dict[str, Any]]:
        """Return full-panel saturated design matrices and coordinates for fitting."""
        n_full = self.X_full.shape[0]
        X_full_xr = xr.DataArray(
            self.X_full,
            dims=["obs_ind", "coeffs"],
            coords={
                "obs_ind": np.arange(n_full),
                "coeffs": self.labels,
            },
        )
        y_full_xr = xr.DataArray(
            self.y_full,
            dims=["obs_ind", "treated_units"],
            coords={"obs_ind": np.arange(n_full), "treated_units": ["unit_0"]},
        )
        return X_full_xr, y_full_xr, build_coords(self.labels, n_full)

    def _finalize(self, group: Literal["prior", "posterior"]) -> None:
        """Compute structural ATT(g, t) and ATT(e) summaries from saturated coefficients."""
        n_full = self.X_full.shape[0]
        X_cf_xr = xr.DataArray(
            self.X_counterfactual,
            dims=["obs_ind", "coeffs"],
            coords={
                "obs_ind": np.arange(n_full),
                "coeffs": self.labels,
            },
        )
        y_pred = self._model_backend.predict(X=X_cf_xr, group=group)
        coeffs = self._model_backend.coefficients(group=group)
        if "treated_units" in coeffs.dims:
            coeffs = coeffs.isel(treated_units=0)

        treated_data = self.data[~self.data["_is_untreated"]].copy()
        pretreatment_data = self.data.iloc[self._get_pretreatment_positions()].copy()

        if has_posterior_draws(coeffs):
            att_group_time, att_event_time, hdi_prob = self._aggregate_etwfe_bayesian(
                coeffs=coeffs,
                y_pred=y_pred,
                treated_data=treated_data,
                pretreatment_data=pretreatment_data,
            )
        else:
            att_group_time, att_event_time = self._aggregate_etwfe_ols(
                coeffs=coeffs,
                y_pred=y_pred,
                treated_data=treated_data,
                pretreatment_data=pretreatment_data,
            )
            hdi_prob = float(HDI_PROB)

        bundle = StaggeredDifferenceInDifferencesResult(
            att_group_time=att_group_time,
            att_event_time=att_event_time,
            y_pred=y_pred,
            hdi_prob=hdi_prob,
        )
        self._assign_bundle(group, bundle)

    def _aggregate_etwfe_bayesian(
        self,
        coeffs: xr.DataArray,
        y_pred: xr.DataArray,
        treated_data: pd.DataFrame,
        pretreatment_data: pd.DataFrame,
        hdi_prob: float = HDI_PROB,
    ) -> tuple[pd.DataFrame, pd.DataFrame, float]:
        """Aggregate posterior draws of structural tau_{g,t} parameters."""
        gt_rows: list[dict[str, Any]] = []
        cell_draws_by_event: dict[int, list[tuple[np.ndarray, int]]] = {}

        all_cells = (
            treated_data[["G", self.time_variable_name, "event_time"]]
            .groupby(["G", self.time_variable_name, "event_time"], observed=True)
            .size()
            .reset_index(name="n_obs")
            .sort_values(["G", self.time_variable_name])
        )

        for row in all_cells.itertuples(index=False):
            cohort = row.G
            period = getattr(row, self.time_variable_name)
            event_time = int(row.event_time)
            n_obs = int(row.n_obs)
            col_label = self._interaction_map.get((cohort, period))

            if col_label is not None and col_label in coeffs.coords["coeffs"].values:
                tau_gt = coeffs.sel(coeffs=col_label).to_numpy()
                lower, upper = hdi_bounds(
                    tau_gt, prob=hdi_prob, flatten_chains_draws=True
                )
                gt_rows.append(
                    {
                        "cohort": cohort,
                        "time": period,
                        "event_time": event_time,
                        "att": float(tau_gt.mean()),
                        "att_lower": lower,
                        "att_upper": upper,
                        "n_obs": n_obs,
                    }
                )
                cell_draws_by_event.setdefault(event_time, []).append((tau_gt, n_obs))
            else:
                gt_rows.append(
                    {
                        "cohort": cohort,
                        "time": period,
                        "event_time": event_time,
                        "att": np.nan,
                        "att_lower": np.nan,
                        "att_upper": np.nan,
                        "n_obs": n_obs,
                    }
                )

        att_group_time = self._mark_non_identified_att_rows(
            pd.DataFrame(
                gt_rows,
                columns=[
                    "cohort",
                    "time",
                    "event_time",
                    "att",
                    "att_lower",
                    "att_upper",
                    "n_obs",
                ],
            )
        )

        # Pre-treatment placebo event times from counterfactual residuals
        et_rows: list[dict[str, Any]] = []
        if len(pretreatment_data) > 0:
            mu_draws = y_pred.isel(treated_units=0).to_numpy()
            pretreat_idx = self._get_pretreatment_positions()
            tau_pre_all = (
                self._observed_outcome.to_numpy()[pretreat_idx]
                - mu_draws[:, :, pretreat_idx]
            )
            event_time_pre = np.asarray(pretreatment_data["event_time"].values)
            event_times_pre = np.unique(event_time_pre[~np.isnan(event_time_pre)])
            if self.event_window is not None:
                event_times_pre = event_times_pre[
                    (event_times_pre >= self.event_window[0])
                    & (event_times_pre <= self.event_window[1])
                ]
            for et in sorted(event_times_pre):
                mask = event_time_pre == et
                tau_e = tau_pre_all[:, :, np.where(mask)[0]].mean(axis=2)
                lower, upper = hdi_bounds(
                    tau_e, prob=hdi_prob, flatten_chains_draws=True
                )
                et_rows.append(
                    {
                        "event_time": int(et),
                        "att": float(tau_e.mean()),
                        "att_lower": lower,
                        "att_upper": upper,
                        "n_obs": int(mask.sum()),
                    }
                )

        # Post-treatment event times: cell-size weighted average of structural tau_{g, g+e}
        event_times_post = sorted(cell_draws_by_event.keys())
        if self.event_window is not None:
            event_times_post = [
                et
                for et in event_times_post
                if self.event_window[0] <= et <= self.event_window[1]
            ]

        for et in event_times_post:
            entries = cell_draws_by_event[et]
            total_n = sum(n for _, n in entries)
            tau_e = sum((n / total_n) * draws for draws, n in entries)
            lower, upper = hdi_bounds(tau_e, prob=hdi_prob, flatten_chains_draws=True)
            et_rows.append(
                {
                    "event_time": int(et),
                    "att": float(tau_e.mean()),
                    "att_lower": lower,
                    "att_upper": upper,
                    "n_obs": int(total_n),
                }
            )

        att_event_time = self._mark_non_identified_att_rows(
            pd.DataFrame(
                et_rows,
                columns=["event_time", "att", "att_lower", "att_upper", "n_obs"],
            )
        )
        return att_group_time, att_event_time, hdi_prob

    def _aggregate_etwfe_ols(
        self,
        coeffs: xr.DataArray,
        y_pred: xr.DataArray,
        treated_data: pd.DataFrame,
        pretreatment_data: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Aggregate OLS point estimates of structural tau_{g,t} parameters."""
        gt_rows: list[dict[str, Any]] = []
        cell_vals_by_event: dict[int, list[tuple[float, int]]] = {}

        all_cells = (
            treated_data[["G", self.time_variable_name, "event_time"]]
            .groupby(["G", self.time_variable_name, "event_time"], observed=True)
            .size()
            .reset_index(name="n_obs")
            .sort_values(["G", self.time_variable_name])
        )

        for row in all_cells.itertuples(index=False):
            cohort = row.G
            period = getattr(row, self.time_variable_name)
            event_time = int(row.event_time)
            n_obs = int(row.n_obs)
            col_label = self._interaction_map.get((cohort, period))

            if col_label is not None and col_label in coeffs.coords["coeffs"].values:
                tau_val = float(coeffs.sel(coeffs=col_label).to_numpy().mean())
                gt_rows.append(
                    {
                        "cohort": cohort,
                        "time": period,
                        "event_time": event_time,
                        "att": tau_val,
                        "att_std": np.nan,
                        "n_obs": n_obs,
                    }
                )
                cell_vals_by_event.setdefault(event_time, []).append((tau_val, n_obs))
            else:
                gt_rows.append(
                    {
                        "cohort": cohort,
                        "time": period,
                        "event_time": event_time,
                        "att": np.nan,
                        "att_std": np.nan,
                        "n_obs": n_obs,
                    }
                )

        att_group_time = self._mark_non_identified_att_rows(
            pd.DataFrame(
                gt_rows,
                columns=[
                    "cohort",
                    "time",
                    "event_time",
                    "att",
                    "att_std",
                    "n_obs",
                ],
            )
        )

        et_rows: list[dict[str, Any]] = []
        if len(pretreatment_data) > 0:
            mu_point = y_pred.isel(treated_units=0).to_numpy().mean(axis=(0, 1))
            pretreat_idx = self._get_pretreatment_positions()
            tau_pre_all = (
                self._observed_outcome.to_numpy()[pretreat_idx] - mu_point[pretreat_idx]
            )
            event_time_pre = np.asarray(pretreatment_data["event_time"].values)
            event_times_pre = np.unique(event_time_pre[~np.isnan(event_time_pre)])
            if self.event_window is not None:
                event_times_pre = event_times_pre[
                    (event_times_pre >= self.event_window[0])
                    & (event_times_pre <= self.event_window[1])
                ]
            for et in sorted(event_times_pre):
                mask = event_time_pre == et
                vals = tau_pre_all[mask]
                std = (
                    float(vals.std(ddof=1) / np.sqrt(len(vals)))
                    if len(vals) > 1
                    else np.nan
                )
                et_rows.append(
                    {
                        "event_time": int(et),
                        "att": float(vals.mean()),
                        "att_std": std,
                        "n_obs": int(mask.sum()),
                    }
                )

        event_times_post = sorted(cell_vals_by_event.keys())
        if self.event_window is not None:
            event_times_post = [
                et
                for et in event_times_post
                if self.event_window[0] <= et <= self.event_window[1]
            ]

        for et in event_times_post:
            entries = cell_vals_by_event[et]
            total_n = sum(n for _, n in entries)
            att_val = sum((n / total_n) * val for val, n in entries)
            et_rows.append(
                {
                    "event_time": int(et),
                    "att": float(att_val),
                    "att_std": np.nan,
                    "n_obs": int(total_n),
                }
            )

        att_event_time = self._mark_non_identified_att_rows(
            pd.DataFrame(
                et_rows,
                columns=["event_time", "att", "att_std", "n_obs"],
            )
        )
        return att_group_time, att_event_time
