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
"""Staggered Difference in Differences (Imputation-based).

This module implements the imputation-based staggered DiD estimator, following
the approach of Borusyak, Jaravel, and Spiess (2024). It handles settings where
different units receive treatment at different times.
"""

import warnings
from typing import Any, Literal

import numpy as np
import pandas as pd
import xarray as xr
from matplotlib import pyplot as plt
from patsy import PatsyError
from sklearn.base import RegressorMixin

from causalpy.constants import HDI_PROB, LEGEND_FONT_SIZE
from causalpy.custom_exceptions import DataException, FormulaException
from causalpy.experiments._response_type import (
    check_response_type,
    finish_response_plot,
    response_metadata,
)
from causalpy.experiments._results import StaggeredDifferenceInDifferencesResult
from causalpy.experiments.model_adapter import build_coords
from causalpy.formula_utils import build_formula_matrices
from causalpy.input_data import DataFrameLike, to_pandas
from causalpy.plot_utils import has_posterior_draws, plot_posterior_over_x
from causalpy.pymc_models import LinearRegression, PyMCModel
from causalpy.reporting import EffectSummary

from .base import BaseExperiment


def _uses_period_index(time: pd.Series) -> bool:
    """Datetime and timedelta grids are period indexes, not numeric lags."""
    return bool(
        pd.api.types.is_datetime64_any_dtype(time)
        or pd.api.types.is_timedelta64_dtype(time)
    )


def _event_time_table_key(value: Any) -> int | float:
    """Keep a real lag. Cast only a lag that is already an integer."""
    number = float(value)
    if number.is_integer():
        return int(number)
    return number


def _label_event_time_column(values: pd.Series) -> pd.Series:
    """Table keys for lags, integral on an integer grid and fractional otherwise."""
    labels = [_event_time_table_key(value) for value in values]
    if all(isinstance(label, int) for label in labels):
        return pd.Series(labels, index=values.index, dtype="int64")
    return pd.Series(labels, index=values.index, dtype="float64")


class StaggeredDifferenceInDifferences(
    BaseExperiment[StaggeredDifferenceInDifferencesResult]
):
    """A class to analyse data from staggered adoption Difference-in-Differences settings.

    This class implements the Borusyak, Jaravel, and Spiess (BJS, 2024)
    imputation estimator for staggered adoption settings. It fits a model on
    untreated observations only (pre-treatment periods for eventually-treated
    units plus all periods for never-treated units), then predicts
    counterfactual outcomes for all observations. Treatment effects are computed
    as the difference between observed and predicted outcomes for treated
    observations.

    Parameters
    ----------
    data : dataframe-like
        Panel data (unit x time observations) as any eager dataframe Narwhals
        supports, such as pandas, Polars, or PyArrow. Converted to pandas
        internally.
    formula : str
        A statistical model formula. Recommended: "y ~ 1 + C(unit) + C(time)"
        for unit and time fixed effects.
    unit_variable_name : str
        Name of the column identifying units.
    time_variable_name : str
        Name of the column identifying time periods. Numeric lags keep their
        original units. Datetime and timedelta lags count positions in the
        sorted observation times. Treatment between two observations uses the
        next observation time as its event-time origin.
    treated_variable_name : str, optional
        Name of the column indicating treatment status (0/1). Defaults to "treated".
    treatment_time_variable_name : str, optional
        Name of the column containing unit-level treatment time (G_i).
        If None, treatment time is inferred from the treated_variable_name column.
    never_treated_value : Any, optional
        Value indicating never-treated units in treatment_time column.
        Defaults to np.inf.
    model : PyMCModel or RegressorMixin, optional
        A model for the untreated outcome. Defaults to LinearRegression.
    event_window : tuple[int, int], optional
        Tuple (min_event_time, max_event_time) to restrict event-time aggregation.
        If None, uses all available event-times.
    reference_event_time : int, optional
        Event-time index associated with plots (reserved for future use).
        Defaults to -1.

    Attributes
    ----------
    result : StaggeredDifferenceInDifferencesResult
        Posterior result bundle, available after :meth:`fit`. Its
        ``att_group_time`` and ``att_event_time`` DataFrames contain aggregated
        estimates and an ``identified`` column; non-identified cells have
        ``NaN`` estimates. ``y_pred`` holds counterfactual predictions and
        ``hdi_prob`` records the interval probability used during aggregation.
    prior_result : StaggeredDifferenceInDifferencesResult
        Prior result bundle, available after :meth:`sample_prior_predictive`
        (or :meth:`fit` with a prior-capable model). It exposes the same fields
        as ``result``, computed from prior rather than posterior draws.
    non_identified_periods_ : set
        Calendar periods with no untreated observations.
    non_identified_cohorts_ : set
        Treatment cohorts with at least one non-identified post-treatment
        ``ATT(g, t)``. A cohort is included when one of its post-treatment
        calendar periods lacks untreated support, or when none of its own units
        has an untreated observation.

    Notes
    -----
    **Estimate extraction**

    The Borusyak-Jaravel-Spiess imputation estimator fits the untreated outcome model using only observations that are not yet treated or never treated. It predicts each treated observation's untreated potential outcome, subtracts that prediction from the observed outcome, and averages the resulting one-sided contrasts into group-time and event-time ATTs. Bayesian aggregation retains posterior uncertainty in ``mu``; OLS aggregation uses point predictions and standard-error approximations.

    Like Interrupted Time Series, this fit-predict-subtract procedure is a reduced-form estimator. The corresponding structural contrast is a saturated regression as in Wooldridge's extended two-way fixed effects (ETWFE) framework, which CausalPy does not currently implement.

    This estimator requires the following identifying assumptions:

    1. **Absorbing treatment**: Once a unit receives treatment, it must remain
       treated in all subsequent periods. Treatment cannot be reversed or
       temporarily suspended. This is validated at runtime.
    2. **Parallel trends**: In the absence of treatment, treated and control
       units would have followed parallel outcome trajectories.
    3. **No anticipation**: Units do not change their behavior in anticipation
       of future treatment.
    4. **Untreated support at each calendar period**: The time fixed effect
       :math:`\\gamma_t` for calendar period :math:`t` is identified only if at
       least one unit is untreated in that period. Without never-treated units,
       post-treatment effects for the last-treated cohort (and any calendar
       periods where every unit is already treated) are not identified.
    5. **Untreated observation of the cohort's own unit**: An ``ATT(g, t)``
       cell also requires at least one untreated observation of a unit in
       cohort :math:`g`. Calendar-period untreated support from other units is
       not enough. A cohort treated in every period it is observed has no such
       observation, so its unit effect is not in the untreated fit.

    CausalPy warns when either condition fails and marks the affected
    ``ATT(g, t)`` and ``ATT(e)`` cells as non-identified (``identified=False``,
    ``NaN`` estimates) in both output tables. Cells of a cohort with no
    untreated observation of its own unit are excluded from the event-time
    average.

    **Panel Balance**: This implementation supports both balanced and unbalanced panel
    data. While balanced panels (where each unit is observed in every time period) are
    common in staggered DiD applications, the imputation-based approach of Borusyak et
    al. (2024) can accommodate unbalanced panels. The key requirement is that treatment
    timing is well-defined for each unit, not that all units are observed in all periods.
    Unit and observation counts in the summary output are computed without assuming
    balanced panels.

    **Lazy lifecycle**

    Construction only validates inputs and builds design matrices — no
    sampling happens. Call :meth:`fit` to sample posterior draws and
    populate :attr:`result`, or :meth:`sample_prior_predictive` to run a
    prior predictive check (inspect it via ``plot(group="prior")``).

    References
    ----------
    Borusyak, K., Jaravel, X., & Spiess, J. (2024). Revisiting Event Study Designs:
    Robust and Efficient Estimation. Review of Economic Studies.

    Examples
    --------
    >>> import causalpy as cp
    >>> from causalpy.data.simulate_data import generate_staggered_did_data
    >>> df = generate_staggered_did_data(n_units=30, n_time_periods=15, seed=42)
    >>> result = cp.StaggeredDifferenceInDifferences(
    ...     df,
    ...     formula="y ~ 1 + C(unit) + C(time)",
    ...     unit_variable_name="unit",
    ...     time_variable_name="time",
    ...     treated_variable_name="treated",
    ...     treatment_time_variable_name="treatment_time",
    ...     model=cp.pymc_models.LinearRegression(
    ...         sample_kwargs={
    ...             "tune": 100,
    ...             "draws": 200,
    ...             "chains": 2,
    ...             "progressbar": False,
    ...         }
    ...     ),
    ... ).fit()  # doctest: +SKIP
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
        super().__init__(model=model)

        # Store parameters
        self.expt_type = "Staggered Difference in Differences"
        self.formula = formula
        self.unit_variable_name = unit_variable_name
        self.time_variable_name = time_variable_name
        self.treated_variable_name = treated_variable_name
        self.treatment_time_variable_name = treatment_time_variable_name
        self.never_treated_value = never_treated_value
        self.event_window = event_window
        self.reference_event_time = reference_event_time

        # to_pandas returns a copy, so the caller's dataframe is left alone
        pandas_data = to_pandas(data)
        pandas_data.index.name = "obs_ind"

        # Input validation
        self.data = pandas_data
        self.input_validation()

        # Step 1: Compute treatment time G_i for each unit
        self._compute_treatment_times()

        self._calendar_period_index: pd.Index | None = None
        self._compute_event_times()

        # Step 3: Identify untreated observations (training set)
        self._identify_untreated_observations()

        # Step 3b: Check calendar-period and own-unit identification support
        self._check_att_identification()

        # Step 4: Build design matrices
        self._build_design_matrices()

    def input_validation(self) -> None:
        """Validate the input data and parameters."""
        # Check required columns exist
        required_cols = [
            self.unit_variable_name,
            self.time_variable_name,
        ]

        for col in required_cols:
            if col not in self.data.columns:
                raise DataException(f"Required column '{col}' not found in data")
            if self.data[col].isna().any():
                raise DataException(
                    f"Required column '{col}' must not contain missing values"
                )

        # Check treated variable exists (either directly or via treatment_time)
        if self.treatment_time_variable_name is not None:
            if self.treatment_time_variable_name not in self.data.columns:
                raise DataException(
                    f"Treatment time column '{self.treatment_time_variable_name}' "
                    "not found in data"
                )
            if self.data[self.treatment_time_variable_name].isna().any():
                raise DataException(
                    f"Treatment time column '{self.treatment_time_variable_name}' "
                    "must not contain missing values"
                )
        elif self.treated_variable_name not in self.data.columns:
            raise DataException(
                f"Treated column '{self.treated_variable_name}' not found in data. "
                "Either provide treated_variable_name or treatment_time_variable_name."
            )
        elif self.data[self.treated_variable_name].isna().any():
            raise DataException(
                f"Treated column '{self.treated_variable_name}' "
                "must not contain missing values"
            )

        # Validate absorbing treatment (once treated, always treated)
        self._validate_absorbing_treatment()

    def _validate_absorbing_treatment(self) -> None:
        """Validate that treatment is absorbing (once treated, always treated)."""
        if self.treated_variable_name not in self.data.columns:
            # Will infer from treatment_time, skip validation here
            return

        for unit in self.data[self.unit_variable_name].unique():
            unit_data = self.data[
                self.data[self.unit_variable_name] == unit
            ].sort_values(self.time_variable_name)
            treated_values = unit_data[self.treated_variable_name].values

            # Find first treated period
            treated_indices = np.where(treated_values == 1)[0]
            if len(treated_indices) == 0:
                continue  # Never treated

            first_treated_idx = treated_indices[0]

            # Check all subsequent periods are also treated
            if not np.all(treated_values[first_treated_idx:] == 1):
                raise DataException(
                    f"Treatment is not absorbing for unit {unit}. "
                    "Once a unit is treated, it must remain treated in all "
                    "subsequent periods."
                )

    def _compute_treatment_times(self) -> None:
        """Compute treatment time G_i for each unit."""
        if self.treatment_time_variable_name is not None:
            # Use provided treatment time column
            # Get unique treatment time per unit
            g_map = (
                self.data.groupby(self.unit_variable_name, observed=True)[
                    self.treatment_time_variable_name
                ]
                .first()
                .to_dict()
            )
            self.data["G"] = self.data[self.unit_variable_name].map(g_map)
        else:
            # Infer from treated variable: G = min{t : D_it = 1}
            g_map = {}
            for unit in self.data[self.unit_variable_name].unique():
                unit_data = self.data[self.data[self.unit_variable_name] == unit]
                treated_times = unit_data.loc[
                    unit_data[self.treated_variable_name] == 1, self.time_variable_name
                ]
                if len(treated_times) == 0:
                    g_map[unit] = self.never_treated_value
                else:
                    g_map[unit] = treated_times.min()
            self.data["G"] = self.data[self.unit_variable_name].map(g_map)

        # Store unique cohorts (excluding never-treated)
        self.cohorts = sorted(
            [g for g in self.data["G"].unique() if g != self.never_treated_value]
        )

    def _compute_event_times(self) -> None:
        """Compute event time for each observation.

        Numeric period indexes stay ``time - G``. A datetime or timedelta time
        column is mapped to the ordered unique observation times before
        subtraction, so a month is one period and a timedelta is never cast to
        float. A treatment time that is not itself an observation uses the
        first observation at or after it as its origin, and does not become
        its own period. Lags in ``(-1, 0)`` stay fractional; only an
        already-integral lag is an int.
        """
        time = self.data[self.time_variable_name]
        cohort = self.data["G"]
        if _uses_period_index(time):
            self._calendar_period_index = pd.Index(time.unique()).sort_values()
            self._reject_treatment_times_after_the_panel(cohort)
            origin = cohort.map(self._cohort_origin_time)
            event_time = pd.Series(
                self._period_codes(time) - self._period_codes(origin),
                index=self.data.index,
            )
        else:
            self._calendar_period_index = None
            # Floating result before missing never-treated values: pandas 3
            # disallows dtype-changing in-place assignment.
            event_time = (time - cohort).astype(float)
        self.data["event_time"] = event_time.where(
            cohort != self.never_treated_value, np.nan
        )

    def _reject_treatment_times_after_the_panel(self, cohort: pd.Series) -> None:
        """Reject a treatment time with no observation at or after it."""
        treated = cohort[cohort != self.never_treated_value].drop_duplicates()
        missing = [
            value for value in treated if pd.isna(self._cohort_origin_time(value))
        ]
        if not missing:
            return
        listed = ", ".join(str(value) for value in missing)
        raise DataException(
            f"Time column '{self.time_variable_name}' has no observation at or "
            f"after treatment time(s) {listed}, so event time cannot be "
            "measured in periods."
        )

    def _cohort_origin_time(self, cohort: Any) -> Any:
        """First observation time at or after ``cohort``.

        Never-treated sentinels and treatment times past the panel return a
        missing value. An on-grid treatment time is its own origin.
        """
        if cohort == self.never_treated_value or pd.isna(cohort):
            return pd.NaT
        ordered = self._calendar_period_index
        assert ordered is not None
        position = ordered.searchsorted(cohort)
        if position == len(ordered):
            return pd.NaT
        return ordered[position]

    def _period_codes(self, values: pd.Series) -> np.ndarray:
        """Period index of observation times. Unknown values, including a sentinel, are NaN."""
        ordered = self._calendar_period_index
        assert ordered is not None
        codes = pd.Series(np.arange(len(ordered), dtype=float), index=ordered)
        return values.map(codes).to_numpy(dtype=float)

    def _identify_untreated_observations(self) -> None:
        """Identify untreated observations for the training set."""
        # Untreated if: (t < G) OR (never-treated)
        is_never_treated = self.data["G"] == self.never_treated_value
        if self._calendar_period_index is None:
            is_pre_treatment = self.data[self.time_variable_name] < self.data["G"]
        else:
            # The stored temporal lag excludes never-treated rows, whose
            # sentinel may be incomparable with the observation times.
            is_pre_treatment = self.data["event_time"] < 0
        self.data["_is_untreated"] = is_never_treated | is_pre_treatment

        # Verify we have some training data
        n_untreated = self.data["_is_untreated"].sum()
        if n_untreated == 0:
            raise DataException(
                "No untreated observations found. Cannot fit the model. "
                "Ensure there are never-treated units or pre-treatment periods."
            )

    def _get_periods_without_untreated_support(self) -> set[Any]:
        """Return calendar periods with zero untreated observations."""
        untreated_periods = set(
            self.data.loc[self.data["_is_untreated"], self.time_variable_name].unique()
        )
        all_periods = set(self.data[self.time_variable_name].unique())
        return all_periods - untreated_periods

    def _get_non_identified_cohorts(self, periods: set[Any]) -> set[Any]:
        """Return cohorts with post-treatment cells in non-identified periods."""
        non_identified_cohorts: set[Any] = set()
        for cohort in self.cohorts:
            for period in periods:
                if period >= cohort:
                    non_identified_cohorts.add(cohort)
                    break
        return non_identified_cohorts

    def _get_cohorts_without_own_untreated_support(self) -> set[Any]:
        """Return cohorts with no untreated observation of their own units."""
        untreated_cohorts = set(self.data.loc[self.data["_is_untreated"], "G"].unique())
        return {cohort for cohort in self.cohorts if cohort not in untreated_cohorts}

    def _cohort_has_own_untreated_support(self, cohort: Any) -> bool:
        """Return whether ``cohort`` has an untreated observation of its own unit."""
        return cohort not in self._cohorts_without_own_untreated_

    def _check_att_identification(self) -> None:
        """Detect non-identified ATT cells and warn when untreated support is missing."""
        self.non_identified_periods_ = self._get_periods_without_untreated_support()
        calendar_cohorts = self._get_non_identified_cohorts(
            self.non_identified_periods_
        )
        self._cohorts_without_own_untreated_ = (
            self._get_cohorts_without_own_untreated_support()
        )
        self.non_identified_cohorts_ = (
            calendar_cohorts | self._cohorts_without_own_untreated_
        )

        if self.non_identified_periods_:
            periods_str = ", ".join(
                str(p) for p in sorted(self.non_identified_periods_)
            )
            cohorts_str = ", ".join(str(c) for c in sorted(calendar_cohorts))
            warnings.warn(
                "No untreated observations in calendar period(s) "
                f"{{{periods_str}}}; treatment effects for cohort(s) "
                f"{{{cohorts_str}}} are not identified at the affected post-treatment "
                "cells. Provide never-treated units or restrict the event window. "
                "Non-identified ATT(g, t) and ATT(e) cells are marked in the output "
                "tables (identified=False) with NaN estimates.",
                UserWarning,
                stacklevel=2,
            )
        if self._cohorts_without_own_untreated_:
            cohorts_str = ", ".join(
                str(c) for c in sorted(self._cohorts_without_own_untreated_)
            )
            warnings.warn(
                "Cohort(s) "
                f"{{{cohorts_str}}} have no untreated observation of their own units; "
                "calendar-period untreated support from other units is not enough. "
                "ATT(g, t) cells for those cohorts are not identified and are excluded "
                "from the event-time average. Non-identified ATT(g, t) and ATT(e) cells "
                "are marked in the output tables (identified=False) with NaN estimates.",
                UserWarning,
                stacklevel=2,
            )

    def _is_calendar_period_identified(self, period: Any) -> bool:
        """Return whether calendar period ``period`` has untreated support."""
        return period not in self.non_identified_periods_

    def _is_group_time_att_identified(self, cohort: Any, period: Any) -> bool:
        """Return whether ``ATT(g, t)`` is identified."""
        return self._cohort_has_own_untreated_support(
            cohort
        ) and self._is_calendar_period_identified(period)

    def _is_event_time_att_identified(self, event_time: float) -> bool:
        """Return whether aggregated ATT(e) is identified.

        Observations from a cohort with no untreated observation of its own unit
        drop out of the average. They do not identify the cell, and they do not
        make it non-identified when an eligible cohort still contributes. A cell
        whose only contributions come from such a cohort is non-identified. An
        event time with no contributing cohort stays identified, matching the
        previous empty-cell result.
        """
        rows = self.data.loc[self.data["event_time"] == event_time]
        if rows.empty:
            return True
        periods = rows.loc[self._event_time_mean_mask(rows), self.time_variable_name]
        return (
            not periods.empty and not periods.isin(self.non_identified_periods_).any()
        )

    def _event_time_mean_mask(self, frame: pd.DataFrame) -> pd.Series:
        """Rows that enter an event-time mean.

        Cohorts with no untreated observation of their own unit are excluded.
        Calendar-period non-identification is applied after aggregation.
        """
        return ~frame["G"].isin(self._cohorts_without_own_untreated_)

    def _eligible_event_positions(
        self, frame: pd.DataFrame, event_time: float
    ) -> np.ndarray:
        """Positions in ``frame`` that enter the ATT(e) mean."""
        eligible = self._event_time_mean_mask(frame).to_numpy()
        match = frame["event_time"].to_numpy() == event_time
        return np.flatnonzero(match & eligible)

    def _append_missing_own_unit_event_rows(self, att_df: pd.DataFrame) -> pd.DataFrame:
        """Restore event times whose only contributions were excluded from the mean.

        Aggregators omit those rows. This writer puts them back with an explicit
        numeric dtype so a later plot cannot see an object ``n_obs``.
        """
        treated = self.data.loc[~self.data["_is_untreated"]]
        if self.event_window is not None:
            treated = treated.loc[
                (treated["event_time"] >= self.event_window[0])
                & (treated["event_time"] <= self.event_window[1])
            ]
        if len(treated) == 0:
            return att_df
        present = {
            _event_time_table_key(event_time)
            for event_time in att_df["event_time"].tolist()
        }
        rows = []
        for event_time, group in treated.groupby("event_time", observed=True):
            if self._eligible_event_positions(treated, event_time).size > 0:
                continue
            event_time_key = _event_time_table_key(event_time)
            if event_time_key in present:
                continue
            row: dict[str, int | float] = {
                "event_time": event_time_key,
                "n_obs": int(len(group)),
            }
            for column in ("att", "att_lower", "att_upper", "att_std"):
                if column in att_df.columns:
                    row[column] = np.nan
            rows.append(row)
        if not rows:
            return att_df
        extra = pd.DataFrame(rows)
        extra["event_time"] = _label_event_time_column(extra["event_time"])
        extra["n_obs"] = extra["n_obs"].astype(int)
        for column in ("att", "att_lower", "att_upper", "att_std"):
            if column in extra.columns:
                extra[column] = extra[column].astype(float)
        if len(att_df) == 0:
            combined = extra.reindex(columns=list(att_df.columns))
        else:
            combined = pd.concat([att_df, extra], ignore_index=True)
        return combined.sort_values("event_time").reset_index(drop=True)

    def _mark_non_identified_att_rows(self, att_df: pd.DataFrame) -> pd.DataFrame:
        """Add ``identified`` and mask non-identified estimates.

        An event-time frame also gains any in-window event time that has treated
        rows, is absent from the frame, and has no row entering the mean.
        """
        is_event_time = (
            "event_time" in att_df.columns and "cohort" not in att_df.columns
        )
        if len(att_df) == 0 and not is_event_time:
            att_df = att_df.copy()
            att_df["identified"] = pd.Series(dtype=bool)
            return att_df

        att_df = att_df.copy()
        if is_event_time:
            att_df = self._append_missing_own_unit_event_rows(att_df)

        if "cohort" in att_df.columns and "time" in att_df.columns:
            att_df["identified"] = [
                self._is_group_time_att_identified(cohort, period)
                for cohort, period in zip(att_df["cohort"], att_df["time"], strict=True)
            ]
        elif "event_time" in att_df.columns:
            if len(att_df) == 0:
                att_df["identified"] = pd.Series(dtype=bool)
            else:
                att_df["identified"] = att_df["event_time"].apply(
                    lambda e: self._is_event_time_att_identified(float(e))
                )
        else:
            att_df["identified"] = True

        value_columns = [
            col
            for col in ("att", "att_lower", "att_upper", "att_std")
            if col in att_df.columns
        ]
        for col in value_columns:
            att_df.loc[~att_df["identified"], col] = np.nan
        return att_df

    def _build_design_matrices(self) -> None:
        """Build design matrices using patsy."""
        # Build design matrix for the full data
        try:
            y, X = build_formula_matrices(self.formula, self.data)
        except PatsyError as err:
            raise FormulaException(f"Unable to evaluate formula: {err}") from err
        self._y_design_info = y.design_info
        self._x_design_info = X.design_info
        self.labels = X.design_info.column_names
        self.outcome_variable_name = y.design_info.column_names[0]

        # Store full design matrix
        self.X_full = np.asarray(X)
        self.y_full = np.asarray(y)
        self._observed_outcome = pd.Series(self.y_full.ravel(), index=self.data.index)

        # Get untreated subset for training
        untreated_mask = np.asarray(self.data["_is_untreated"].values, dtype=bool)
        self.X_train = self.X_full[untreated_mask]
        self.y_train = self.y_full[untreated_mask]

    def _fit_inputs(self) -> tuple[xr.DataArray, xr.DataArray, dict[str, Any]]:
        """Return the untreated-subset design matrices and coordinates for build.

        The model is built (and later sampled) on untreated observations
        only: pre-treatment periods of eventually-treated units plus all
        periods of never-treated units.
        """
        n_train = self.X_train.shape[0]
        X_train = xr.DataArray(
            self.X_train,
            dims=["obs_ind", "coeffs"],
            coords={
                "obs_ind": np.arange(n_train),
                "coeffs": self.labels,
            },
        )
        y_train = xr.DataArray(
            self.y_train,
            dims=["obs_ind", "treated_units"],
            coords={"obs_ind": np.arange(n_train), "treated_units": ["unit_0"]},
        )
        return X_train, y_train, build_coords(self.labels, n_train)

    def _finalize(self, group: Literal["prior", "posterior"]) -> None:
        """Compute the group's result bundle from its draws and assign it.

        The base class samples the requested draw group before calling
        this, so no fitting happens here. The body is the historical
        predict-and-aggregate pipeline: predict counterfactual outcomes
        for every observation conditioned on ``group``, aggregate the
        resulting treatment effects into group-time and event-time ATT
        tables, and store everything in a result bundle. Prior draws are
        aggregated identically so prior plausibility checks can reuse the
        same readers.
        """
        n_full = self.X_full.shape[0]
        X_full_xr = xr.DataArray(
            self.X_full,
            dims=["obs_ind", "coeffs"],
            coords={
                "obs_ind": np.arange(n_full),
                "coeffs": self.labels,
            },
        )
        y_pred = self._model_backend.predict(X=X_full_xr, group=group)

        treated_data = self.data[~self.data["_is_untreated"]].copy()

        # Also get pre-treatment data for eventually-treated units (placebo
        # check): G != never_treated_value AND event_time < 0
        pretreatment_data = self.data.iloc[self._get_pretreatment_positions()].copy()

        # The two helpers compute genuinely different statistics: equal-tailed bounds
        # need posterior draws, sample dispersion needs only point residuals.
        if has_posterior_draws(y_pred):
            att_group_time, att_event_time, hdi_prob = self._aggregate_effects_bayesian(
                y_pred=y_pred,
                treated_data=treated_data,
                pretreatment_data=pretreatment_data,
            )
        else:
            att_group_time, att_event_time = self._aggregate_effects_ols(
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

    def _aggregate_effects_bayesian(
        self,
        y_pred: xr.DataArray,
        treated_data: pd.DataFrame,
        pretreatment_data: pd.DataFrame,
        hdi_prob: float = HDI_PROB,
    ) -> tuple[pd.DataFrame, pd.DataFrame, float]:
        """Aggregate effects for a draw-carrying prediction container.

        Parameters
        ----------
        y_pred : xarray.DataArray
            Counterfactual draws for every observation.
        treated_data : pandas.DataFrame
            DataFrame containing only treated observations (event_time >= 0)
        pretreatment_data : pandas.DataFrame
            DataFrame containing pre-treatment observations from eventually-treated
            units (event_time < 0) for placebo check
        hdi_prob : float, optional
            Probability mass for the equal-tailed interval bounds. Defaults to
            :data:`~causalpy.constants.HDI_PROB` (currently 0.94).

        Returns
        -------
        tuple[:class:`pandas.DataFrame`, :class:`pandas.DataFrame`, float]
            The group-time ATT table, event-time ATT table, and interval probability.
        """
        lower_pct = (1 - hdi_prob) / 2 * 100
        upper_pct = (1 + hdi_prob) / 2 * 100

        # Get posterior draws for mu
        mu_draws = y_pred.isel(treated_units=0)

        # Get observed y for all observations
        y_observed = self._observed_outcome.to_numpy()

        # Compute tau draws for all observations
        # tau_draws has shape (chain, draw, obs_ind)
        tau_draws_all = y_observed - mu_draws.values

        # Get treated observation indices for group-time ATTs
        _is_untreated = np.asarray(self.data["_is_untreated"].values, dtype=bool)
        treated_mask = ~_is_untreated
        treated_indices = np.where(treated_mask)[0]
        tau_draws_treated = tau_draws_all[:, :, treated_indices]
        event_time_treated = np.asarray(treated_data["event_time"].values)

        # --- Group-time ATTs (post-treatment only) ---
        gt_groups = treated_data.groupby(
            ["G", self.time_variable_name], observed=True
        ).indices
        att_gt_rows: list[dict] = []
        for key, positions in gt_groups.items():
            g_val = key[0]
            t_val = key[1]
            tau_gt = tau_draws_treated[:, :, positions].mean(axis=2)
            att_gt_rows.append(
                {
                    "cohort": g_val,
                    "time": t_val,
                    "att": float(tau_gt.mean()),
                    "att_lower": float(np.percentile(tau_gt, lower_pct)),
                    "att_upper": float(np.percentile(tau_gt, upper_pct)),
                }
            )
        att_group_time = self._mark_non_identified_att_rows(pd.DataFrame(att_gt_rows))

        # --- Event-time ATTs (including pre-treatment placebo) ---
        att_et_rows: list[dict] = []

        # Pre-treatment placebo effects (event_time < 0)
        if len(pretreatment_data) > 0:
            pretreat_idx_positions = self._get_pretreatment_positions()
            tau_draws_pretreat = tau_draws_all[:, :, pretreat_idx_positions]
            event_time_pretreat = np.asarray(pretreatment_data["event_time"].values)

            event_times_pre = np.unique(
                event_time_pretreat[~np.isnan(event_time_pretreat)]
            )
            # Apply event window filter if specified
            if self.event_window is not None:
                event_times_pre = event_times_pre[
                    (event_times_pre >= self.event_window[0])
                    & (event_times_pre <= self.event_window[1])
                ]

            for e in sorted(event_times_pre):
                e_mask = event_time_pretreat == e
                if e_mask.sum() == 0:
                    continue
                positions_arr = np.where(e_mask)[0]
                tau_e = tau_draws_pretreat[:, :, positions_arr].mean(axis=2)
                att_et_rows.append(
                    {
                        "event_time": _event_time_table_key(e),
                        "att": float(tau_e.mean()),
                        "att_lower": float(np.percentile(tau_e, lower_pct)),
                        "att_upper": float(np.percentile(tau_e, upper_pct)),
                        "n_obs": int(e_mask.sum()),
                    }
                )

        # Post-treatment effects (event_time >= 0)
        event_times_post = np.unique(event_time_treated[~np.isnan(event_time_treated)])
        if self.event_window is not None:
            event_times_post = event_times_post[
                (event_times_post >= self.event_window[0])
                & (event_times_post <= self.event_window[1])
            ]

        for e in sorted(event_times_post):
            positions_arr = self._eligible_event_positions(treated_data, e)
            if positions_arr.size == 0:
                continue
            tau_e = tau_draws_treated[:, :, positions_arr].mean(axis=2)
            att_et_rows.append(
                {
                    "event_time": _event_time_table_key(e),
                    "att": float(tau_e.mean()),
                    "att_lower": float(np.percentile(tau_e, lower_pct)),
                    "att_upper": float(np.percentile(tau_e, upper_pct)),
                    "n_obs": int(positions_arr.size),
                }
            )

        # Name the columns. An empty event window has no rows, and
        # ``DataFrame([])`` would otherwise drop the schema that
        # ``summary()`` and ``effect_summary`` read.
        att_event_time = self._mark_non_identified_att_rows(
            pd.DataFrame(
                att_et_rows,
                columns=["event_time", "att", "att_lower", "att_upper", "n_obs"],
            )
        )

        return att_group_time, att_event_time, hdi_prob

    def _aggregate_effects_ols(
        self,
        y_pred: xr.DataArray,
        treated_data: pd.DataFrame,
        pretreatment_data: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Aggregate effects for an OLS model (point estimates only).

        Parameters
        ----------
        y_pred : xarray.DataArray
            Point counterfactual predictions for every observation (with
            singleton ``chain``/``draw`` dimensions).
        treated_data : pandas.DataFrame
            DataFrame containing only treated observations (event_time >= 0)
        pretreatment_data : pandas.DataFrame
            DataFrame containing pre-treatment observations from eventually-treated
            units (event_time < 0) for placebo check

        Returns
        -------
        tuple[:class:`pandas.DataFrame`, :class:`pandas.DataFrame`]
            The group-time ATT table and the event-time ATT table.
        """
        # Point counterfactual predictions per observation; treatment
        # effects are observed outcome minus prediction.
        y_hat0 = y_pred.mean(dim=["chain", "draw"]).isel(treated_units=0).values
        treated_positions = np.flatnonzero(~self.data["_is_untreated"].to_numpy())
        tau_hat = self._observed_outcome.to_numpy() - y_hat0
        treated_data["tau_hat"] = tau_hat[treated_positions]

        # --- Group-time ATTs (post-treatment only) ---
        att_gt = (
            treated_data.groupby(["G", self.time_variable_name], observed=True)[
                "tau_hat"
            ]
            .agg(["mean", "std", "count"])
            .reset_index()
        )
        att_gt.columns = ["cohort", "time", "att", "att_std", "n_obs"]
        att_group_time = self._mark_non_identified_att_rows(att_gt)

        # --- Event-time ATTs (including pre-treatment placebo) ---
        # Compute tau_hat for pre-treatment observations (residuals)
        if len(pretreatment_data) > 0:
            pretreatment_data["tau_hat"] = tau_hat[self._get_pretreatment_positions()]

        # Combine pre-treatment and post-treatment for event-time aggregation
        event_data = pd.concat([pretreatment_data, treated_data], ignore_index=True)

        # Apply event window filter if specified
        if self.event_window is not None:
            event_data = event_data[
                (event_data["event_time"] >= self.event_window[0])
                & (event_data["event_time"] <= self.event_window[1])
            ]

        eligible_event = event_data.loc[self._event_time_mean_mask(event_data)]
        if len(eligible_event) == 0:
            att_et = pd.DataFrame(
                {
                    "event_time": pd.Series(dtype="int64"),
                    "att": pd.Series(dtype="float64"),
                    "att_std": pd.Series(dtype="float64"),
                    "n_obs": pd.Series(dtype="int64"),
                }
            )
        else:
            att_et = (
                eligible_event.groupby("event_time", observed=True)["tau_hat"]
                .agg(["mean", "std", "count"])
                .reset_index()
            )
            att_et.columns = ["event_time", "att", "att_std", "n_obs"]
            att_et["event_time"] = _label_event_time_column(att_et["event_time"])
        att_event_time = self._mark_non_identified_att_rows(att_et)

        return att_group_time, att_event_time

    def summary(
        self, round_to: int | None = 2, include_group_time: bool = False
    ) -> None:
        """Print summary of main results.

        Parameters
        ----------
        round_to : int, optional
            Number of decimals for rounding. Defaults to 2.
        include_group_time : bool
            Whether to print the disaggregated cohort-by-calendar-time
            ``ATT(g, t)`` table after the event-time estimates. Defaults to
            ``False``.
        """
        bundle = self.result
        print(f"{self.expt_type:=^80}")
        print(f"Formula: {self.formula}")
        print(f"Number of units: {self.data[self.unit_variable_name].nunique()}")
        print(f"Number of time periods: {self.data[self.time_variable_name].nunique()}")
        print(f"Treatment cohorts: {self.cohorts}")
        n_never_treated = self.data.loc[
            self.data["G"] == self.never_treated_value, self.unit_variable_name
        ].nunique()
        print(f"Never-treated units: {n_never_treated}")
        print("\nEvent-time estimates:")
        att_et = bundle.att_event_time.copy()
        # Add indicator column for clarity
        att_et["type"] = att_et["event_time"].apply(
            lambda x: "placebo" if x < 0 else "ATT"
        )
        # Reorder columns to put type first
        cols = ["event_time", "type"] + [
            c for c in att_et.columns if c not in ["event_time", "type"]
        ]
        print(att_et[cols].to_string(index=False))
        if include_group_time:
            print("\nGroup-time estimates:")
            print(bundle.att_group_time.to_string(index=False))
        print("\nModel coefficients:")
        self.print_coefficients(round_to)

    def _bundle_for_response(
        self,
        bundle: StaggeredDifferenceInDifferencesResult,
        *,
        response_type: str,
        group: Literal["prior", "posterior"],
        hdi_prob: float | None = None,
    ) -> StaggeredDifferenceInDifferencesResult:
        """Select noisy outcomes and aggregate observed-minus-predictive draws.

        Aggregation uses the same cohort eligibility and alignment as the
        expectation result. The canonical result and its ATT summaries remain
        unchanged. Existing aggregators produce equal-tailed intervals.
        """
        if check_response_type(response_type) == "expectation":
            return bundle
        X = xr.DataArray(
            self.X_full,
            dims=("obs_ind", "coeffs"),
            coords={"obs_ind": bundle.y_pred.obs_ind, "coeffs": self.labels},
        )
        predictions = self._model_backend.predict_response(
            X=X, quantity="y_hat", group=group
        )
        probability = bundle.hdi_prob if hdi_prob is None else hdi_prob
        group_time, event_time, probability = self._aggregate_effects_bayesian(
            y_pred=predictions,
            treated_data=self.data.loc[~self.data["_is_untreated"]],
            pretreatment_data=self.data.iloc[self._get_pretreatment_positions()],
            hdi_prob=probability,
        )
        return StaggeredDifferenceInDifferencesResult(
            y_pred=predictions,
            att_group_time=group_time,
            att_event_time=event_time,
            hdi_prob=probability,
        )

    def plot(
        self,
        *,
        group: Literal["prior", "posterior"] = "posterior",
        hdi_prob: float | None = None,
        response_type: Literal["expectation", "prediction"] = "expectation",
        show_response_annotation: bool | None = None,
        figsize: tuple[float, float] = (10, 6),
        show: bool = True,
        legend_kwargs: dict[str, Any] | None = None,
    ) -> tuple[plt.Figure, list[plt.Axes]]:
        """Plot the staggered difference-in-differences event study.

        Parameters
        ----------
        group : {"prior", "posterior"}, default "posterior"
            Which draw group to plot. ``"prior"`` renders a single-panel
            prior predictive check — the observed aggregate outcome against
            the prior-implied counterfactual — and requires
            :meth:`sample_prior_predictive`; ``"posterior"`` (default)
            renders the event study and requires :meth:`fit`. The two
            groups intentionally return different axes layouts.
        hdi_prob : float, optional
            Interval probability. Posterior effects use equal-tailed intervals.
            In expectation mode an explicit value must match the stored
            ``result.hdi_prob``. In predictive mode bounds are recomputed.
            For ``group="prior"``, this controls the outcome band's HDI. Pass
            ``None`` (the default) to use the stored value. Ignored for OLS models.
        response_type : {"expectation", "prediction"}, default "expectation"
            ``"prediction"`` aggregates observed-minus-predictive differences,
            including observation noise. Intervals are equal-tailed and are
            recomputed at ``hdi_prob`` in predictive mode. Stored ATT summaries
            remain expectation-based. Point-estimate backends reject this mode.
        show_response_annotation : bool, optional
            Add a target/interval note to draw-based plots by default.
            ``False`` suppresses it.
        figsize : tuple of (float, float)
            Width and height of the figure in inches, passed to
            :func:`matplotlib.pyplot.subplots`. Defaults to ``(10, 6)``.
        show : bool
            Whether to automatically display the plot. Defaults to ``True``.
        legend_kwargs : dict, optional
            Keyword arguments to adjust legend placement and styling.
            Supported keys: ``loc``, ``bbox_to_anchor``, ``fontsize``,
            ``frameon``, ``title`` (``bbox_transform`` is accepted alongside
            ``bbox_to_anchor``). The existing legend is modified **in
            place** so that custom handles are preserved.

        Returns
        -------
        fig : :class:`~matplotlib.figure.Figure`
            The figure that was created.
        ax : list of :class:`~matplotlib.axes.Axes`
            A single-element list containing the event-study axes.
        """
        return self._render_plot(
            show=show,
            legend_kwargs=legend_kwargs,
            group=group,
            hdi_prob=hdi_prob,
            response_type=response_type,
            show_response_annotation=show_response_annotation,
            figsize=figsize,
        )

    def plot_group_time(
        self,
        *,
        group: Literal["prior", "posterior"] = "posterior",
        hdi_prob: float | None = None,
        response_type: Literal["expectation", "prediction"] = "expectation",
        show_response_annotation: bool | None = None,
        layout: Literal["facet", "overlay"] = "facet",
        x_axis: Literal["event_time", "calendar_time"] = "event_time",
        include_placebo: bool = True,
        figsize: tuple[float, float] | None = None,
        show: bool = True,
        legend_kwargs: dict[str, Any] | None = None,
    ) -> tuple[plt.Figure, list[plt.Axes]]:
        """Plot cohort-specific ``ATT(g, t)`` trajectories.

        Parameters
        ----------
        group : {"prior", "posterior"}, default "posterior"
            Which draw group to plot. ``"prior"`` renders a single-panel
            prior predictive check and requires
            :meth:`sample_prior_predictive`; ``"posterior"`` (default)
            renders the cohort trajectories and requires :meth:`fit`.
        hdi_prob : float, optional
            Interval probability. Posterior effects use equal-tailed intervals.
            In expectation mode an explicit value must match the stored
            ``result.hdi_prob``. In predictive mode bounds are recomputed.
            For ``group="prior"``, this controls the outcome band's HDI. Pass
            ``None`` (the default) to use the stored value. Ignored for OLS models.
        layout : {"facet", "overlay"}
            Plot layout. ``"facet"`` draws one row per cohort and
            ``"overlay"`` draws all cohorts on a single axes. Defaults to
            ``"facet"``.
        x_axis : {"event_time", "calendar_time"}
            Time scale for the cohort trajectories. ``"event_time"`` plots
            each cohort against periods since treatment, giving an
            ``ATT(g, e)`` view derived from ``ATT(g, t)``. ``"calendar_time"``
            plots each cohort against calendar time ``t``. Defaults to
            ``"event_time"``.
        include_placebo : bool
            Whether to include pre-treatment residual estimates for
            eventually-treated cohorts as placebo diagnostics. Defaults to
            ``True``.
        response_type : {"expectation", "prediction"}, default "expectation"
            ``"prediction"`` aggregates observed-minus-predictive differences,
            including observation noise. Intervals are equal-tailed and are
            recomputed at ``hdi_prob`` in predictive mode. Stored ATT summaries
            remain expectation-based. Point-estimate backends reject this mode.
        show_response_annotation : bool, optional
            Add a target/interval note to draw-based plots by default.
            ``False`` suppresses it.
        figsize : tuple of (float, float), optional
            Width and height of the figure in inches, passed to
            :func:`matplotlib.pyplot.subplots`. Defaults to a height scaled by
            the number of cohorts when ``layout="facet"`` and ``(10, 6)``
            when ``layout="overlay"``. For ``group="prior"``, the default
            single-panel figure size is ``(10, 4)``.
        show : bool
            Whether to automatically display the plot. Defaults to ``True``.
        legend_kwargs : dict, optional
            Keyword arguments to adjust legend placement and styling.
            Supported keys: ``loc``, ``bbox_to_anchor``, ``fontsize``,
            ``frameon``, ``title`` (``bbox_transform`` is accepted alongside
            ``bbox_to_anchor``). The existing legend is modified **in place**
            so that custom handles are preserved.

        Returns
        -------
        fig : :class:`~matplotlib.figure.Figure`
            The figure that was created.
        ax : list of :class:`~matplotlib.axes.Axes`
            Axes containing the cohort trajectories. The list has one axes
            per cohort when ``layout="facet"`` and one axes when
            ``layout="overlay"``.
        """
        return self._render_plot(
            show=show,
            legend_kwargs=legend_kwargs,
            group=group,
            hdi_prob=hdi_prob,
            response_type=response_type,
            show_response_annotation=show_response_annotation,
            layout=layout,
            x_axis=x_axis,
            include_placebo=include_placebo,
            figsize=figsize,
            view="group_time",
        )

    def _plot(
        self,
        *,
        group: Literal["prior", "posterior"] = "posterior",
        hdi_prob: float | None = None,
        response_type: Literal["expectation", "prediction"] = "expectation",
        show_response_annotation: bool | None = None,
        figsize: tuple[float, float] | None = (10, 6),
        view: Literal["event_time", "group_time"] = "event_time",
        layout: Literal["facet", "overlay"] = "facet",
        x_axis: Literal["event_time", "calendar_time"] = "event_time",
        include_placebo: bool = True,
        **kwargs: Any,
    ) -> tuple[plt.Figure, list[plt.Axes]]:
        """Plot the event study or cohort trajectories.

        Consumes the resolved group bundle injected by
        :meth:`~causalpy.experiments.base.BaseExperiment._render_plot`.

        Parameters
        ----------
        group : {"prior", "posterior"}
            ``"prior"`` renders the reduced single-panel prior-check figure
            via :meth:`_plot_prior_checks`; ``"posterior"`` renders the
            event study or cohort trajectories.
        hdi_prob : float, optional
            Interval probability. Posterior effects use equal-tailed intervals.
            In expectation mode an explicit value must match the stored
            ``bundle.hdi_prob``. In predictive mode bounds are recomputed.
            For ``group="prior"``, this controls the outcome band's HDI. Pass
            ``None`` (the default) to use the stored value. Ignored for OLS models.
        figsize : tuple of (float, float), optional
            Width and height of the figure in inches. Defaults to ``(10, 6)``.
        view : {"event_time", "group_time"}, optional
            Plot view to render. ``"event_time"`` draws the aggregated event
            study and ``"group_time"`` draws cohort-specific ``ATT(g, t)``
            trajectories. Defaults to ``"event_time"``.
        layout : {"facet", "overlay"}, optional
            Plot layout for the ``"group_time"`` view. Defaults to
            ``"facet"``.
        x_axis : {"event_time", "calendar_time"}, optional
            Time scale for the ``"group_time"`` view. Defaults to
            ``"event_time"``.
        include_placebo : bool, optional
            Whether to include pre-treatment residual estimates in the
            ``"group_time"`` view. Defaults to ``True``.

        Returns
        -------
        tuple of :class:`~matplotlib.figure.Figure` and list of :class:`~matplotlib.axes.Axes`
            Figure and axes objects.
        """
        bundle = self._bundle_for_response(
            self._require_bundle(group),
            response_type=response_type,
            group=group,
            hdi_prob=hdi_prob,
        )
        if group == "prior":
            fig, axes = self._plot_prior_checks(
                bundle=bundle,
                hdi_prob=hdi_prob,
                figsize=figsize,
            )
        else:
            if (
                has_posterior_draws(bundle.y_pred)
                and hdi_prob is not None
                and hdi_prob != bundle.hdi_prob
            ):
                raise ValueError(
                    "StaggeredDiD equal-tailed bounds are computed during effect aggregation. "
                    f"The stored interval probability is {bundle.hdi_prob}, but plot() received "
                    f"hdi_prob={hdi_prob}. Omit it to use the stored value."
                )
            estimate_label = (
                "Predictive difference" if response_type == "prediction" else "ATT"
            )
            ylabel = "Predictive difference" if response_type == "prediction" else None
            if view == "group_time":
                fig, axes = self._plot_group_time(
                    bundle=bundle,
                    figsize=figsize,
                    layout=layout,
                    x_axis=x_axis,
                    include_placebo=include_placebo,
                    estimate_label=estimate_label,
                    ylabel=ylabel,
                )
            elif view == "event_time":
                fig, axes = self._plot_event_time(
                    bundle=bundle,
                    figsize=figsize,
                    estimate_label=estimate_label,
                    ylabel=ylabel or "Effect Estimate",
                )
            else:
                raise ValueError("view must be 'event_time' or 'group_time'")
        return finish_response_plot(
            fig,
            axes,
            response_type=response_type,
            group=group,
            target="difference" if group == "posterior" else "outcome",
            ci_prob=bundle.hdi_prob if hdi_prob is None else hdi_prob,
            ci_kind="eti" if group == "posterior" else "hdi",
            kind="ribbon",
            show_response_annotation=show_response_annotation,
            has_draws=has_posterior_draws(bundle.y_pred),
        )

    def _plot_event_time(
        self,
        *,
        bundle: StaggeredDifferenceInDifferencesResult,
        figsize: tuple[float, float] | None,
        estimate_label: str,
        ylabel: str,
    ) -> tuple[plt.Figure, list[plt.Axes]]:
        """Render the selected bundle's event-time estimates."""
        with_uncertainty = has_posterior_draws(bundle.y_pred)
        fig, ax = plt.subplots(1, 1, figsize=figsize)

        att_et = bundle.att_event_time.copy()

        # Separate pre-treatment (placebo) and post-treatment (ATT)
        pre_treatment = att_et[att_et["event_time"] < 0]
        post_treatment = att_et[att_et["event_time"] >= 0]

        for frame, marker, color, label, size, alpha in (
            (pre_treatment, "s", "gray", "Placebo estimate", 7, 0.7),
            (post_treatment, "o", "C0", f"{estimate_label} estimate", 8, 1.0),
        ):
            if len(frame) == 0:
                continue
            if with_uncertainty:
                midpoint = (frame["att_lower"] + frame["att_upper"]) / 2
                half_width = (frame["att_upper"] - frame["att_lower"]) / 2
                ax.errorbar(
                    frame["event_time"],
                    midpoint,
                    yerr=half_width,
                    fmt="none",
                    capsize=4,
                    capthick=2,
                    color=color,
                    alpha=alpha,
                )
                label += f" ({bundle.hdi_prob * 100:g}% ETI)"
            elif "att_std" in frame.columns:
                se = frame["att_std"] / np.sqrt(frame["n_obs"])
                ax.errorbar(
                    frame["event_time"],
                    frame["att"],
                    yerr=1.96 * se,
                    fmt="none",
                    capsize=4,
                    capthick=2,
                    color=color,
                    alpha=0.5,
                )
            ax.plot(
                frame["event_time"],
                frame["att"],
                marker=marker,
                linestyle="none",
                markersize=size,
                color=color,
                alpha=alpha,
                label=label,
                zorder=3,
            )

        # Add horizontal line at zero
        ax.axhline(y=0, color="black", linestyle="--", linewidth=1, alpha=0.7)

        onset = self._event_time_plot_boundary()
        ax.axvline(x=onset, color="red", linestyle="-", linewidth=2, alpha=0.7)

        # Shade pre-treatment region
        event_min = att_et["event_time"].min()
        if event_min < 0:
            ax.axvspan(
                event_min + onset,
                onset,
                alpha=0.1,
                color="gray",
            )

        # Labels and formatting
        ax.set_xlabel("Event Time (periods relative to treatment)", fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_title("Staggered DiD Event Study", fontsize=14)
        ax.legend(fontsize=LEGEND_FONT_SIZE)

        # Show the stored lags as ticks.
        ax.set_xticks(att_et["event_time"].values)

        return fig, [ax]

    def _plot_prior_checks(
        self,
        *,
        bundle: StaggeredDifferenceInDifferencesResult,
        hdi_prob: float | None,
        figsize: tuple[float, float] | None,
    ) -> tuple[plt.Figure, list[plt.Axes]]:
        """Render the reduced prior-check panel set.

        The observed aggregate outcome (mean across units per calendar
        period) is drawn against the prior-implied counterfactual.
        Prior-implied bands are typically far wider than the data, so
        impact-style panels are dropped rather than autoscaled into
        uselessness — the question a prior check answers is whether the
        prior counterfactual is plausible against the observed series, and
        one panel suffices.
        """
        pred = bundle.y_pred.isel(treated_units=0)
        obs_df = pd.DataFrame(
            {
                self.time_variable_name: self.data[self.time_variable_name].to_numpy(),
                "y": self._observed_outcome.to_numpy(),
            }
        )
        period_means = obs_df.groupby(self.time_variable_name, sort=True)["y"].mean()
        periods = period_means.index.to_numpy()
        time_vals = obs_df[self.time_variable_name].to_numpy()
        agg_pred = xr.concat(
            [
                pred.isel(obs_ind=np.where(time_vals == p)[0]).mean("obs_ind")
                for p in periods
            ],
            dim="obs_ind",
        )

        fig, ax = plt.subplots(
            1, 1, figsize=figsize if figsize is not None else (10, 4)
        )
        h_line, h_patch = plot_posterior_over_x(
            periods,
            agg_pred,
            ax=ax,
            ci_prob=bundle.hdi_prob if hdi_prob is None else hdi_prob,
            kind="ribbon",
            ci_kind="hdi",
            plot_hdi_kwargs={"color": "C0"},
        )
        ax.plot(periods, period_means.to_numpy(), "k.", label="Observations")
        ax.set(
            title="Prior predictive check",
            xlabel=str(self.time_variable_name),
            ylabel=self.outcome_variable_name,
        )
        ax.legend(
            handles=[(h_line, h_patch)],
            labels=["Prior counterfactual"],
            fontsize=LEGEND_FONT_SIZE,
        )
        return fig, [ax]

    def _plot_group_time(
        self,
        *,
        bundle: StaggeredDifferenceInDifferencesResult,
        figsize: tuple[float, float] | None = None,
        layout: Literal["facet", "overlay"] = "facet",
        x_axis: Literal["event_time", "calendar_time"] = "event_time",
        include_placebo: bool = True,
        estimate_label: str = "ATT",
        ylabel: str | None = None,
    ) -> tuple[plt.Figure, list[plt.Axes]]:
        """Plot cohort-time ``ATT(g, t)`` trajectories."""
        att_gt, x_col, x_label, y_label = self._get_group_time_plot_data(
            bundle=bundle, x_axis=x_axis, include_placebo=include_placebo
        )
        cohort_groups = list(att_gt.groupby("cohort", observed=True, sort=True))
        sharex = x_axis == "event_time"
        fig, axes = self._make_group_time_axes(
            att_gt=att_gt,
            layout=layout,
            figsize=figsize,
            sharex=sharex,
            sharey=layout == "facet",
        )

        for cohort_idx, (cohort, cohort_data) in enumerate(cohort_groups):
            ax = axes[cohort] if layout == "facet" else axes["overlay"]
            self._plot_group_time_segment(
                ax=ax,
                cohort_data=cohort_data[cohort_data["type"] == "placebo"],
                x_col=x_col,
                line_type="placebo",
                color="gray" if layout == "facet" else f"C{cohort_idx % 10}",
                label=(
                    "Placebo estimate"
                    if layout == "facet"
                    else f"Cohort {cohort} placebo"
                ),
            )
            self._plot_group_time_segment(
                ax=ax,
                cohort_data=cohort_data[cohort_data["type"] == "ATT"],
                x_col=x_col,
                line_type="ATT",
                color="C0" if layout == "facet" else f"C{cohort_idx % 10}",
                label=(
                    f"{estimate_label} estimate"
                    if layout == "facet"
                    else f"Cohort {cohort} {estimate_label}"
                ),
            )
            self._format_group_time_axis(
                ax=ax,
                cohort=cohort if layout == "facet" else None,
                x_label=self._get_group_time_axis_label(
                    x_label=x_label,
                    layout=layout,
                    sharex=sharex,
                    axis_index=cohort_idx,
                    n_axes=len(cohort_groups),
                ),
                y_label=ylabel or y_label,
                x_axis=x_axis,
                treatment_time=cohort,
            )
            ax.legend(fontsize=LEGEND_FONT_SIZE)

        if layout == "overlay":
            axes["overlay"].legend(title="Treatment cohort", fontsize=LEGEND_FONT_SIZE)

        return fig, list(axes.values())

    def _get_group_time_plot_data(
        self,
        *,
        bundle: StaggeredDifferenceInDifferencesResult,
        x_axis: Literal["event_time", "calendar_time"],
        include_placebo: bool,
    ) -> tuple[pd.DataFrame, str, str, str]:
        """Return cohort-time data with the requested plotting time scale."""
        if x_axis not in {"event_time", "calendar_time"}:
            raise ValueError("x_axis must be 'event_time' or 'calendar_time'")

        att_gt = bundle.att_group_time.sort_values(["cohort", "time"]).copy()
        att_gt["type"] = "ATT"
        if include_placebo:
            att_gt = pd.concat(
                [self._get_group_time_placebo_data(bundle=bundle), att_gt],
                ignore_index=True,
                sort=False,
            ).sort_values(["cohort", "time"])

        y_label = "ATT(g, e)" if x_axis == "event_time" else "ATT(g, t)"
        if include_placebo:
            y_label = f"{y_label} / placebo"

        if x_axis == "event_time":
            att_gt = self._attach_stored_event_time(att_gt)
            return (
                att_gt,
                "event_time",
                "Event Time (periods relative to treatment)",
                y_label,
            )
        if pd.api.types.is_timedelta64_dtype(self.data[self.time_variable_name]):
            att_gt["time"] = pd.to_timedelta(att_gt["time"]) / pd.Timedelta(days=1)
            return att_gt, "time", "Calendar Time (days)", y_label
        return att_gt, "time", "Calendar Time", y_label

    def _get_group_time_placebo_data(
        self, *, bundle: StaggeredDifferenceInDifferencesResult
    ) -> pd.DataFrame:
        """Return cohort-time placebo estimates for eventually-treated units.

        The two helpers compute genuinely different statistics: equal-tailed bounds
        need posterior draws, sample dispersion needs only point residuals.
        """
        if has_posterior_draws(bundle.y_pred):
            return self._get_group_time_placebo_data_bayesian(bundle=bundle)
        return self._get_group_time_placebo_data_ols(bundle=bundle)

    def _get_pretreatment_positions(self) -> np.ndarray:
        """Return row positions of pre-treatment, eventually-treated observations."""
        is_eventually_treated = self.data["G"] != self.never_treated_value
        is_pre_treatment = self.data["event_time"] < 0
        return np.flatnonzero((is_eventually_treated & is_pre_treatment).to_numpy())

    def _get_group_time_placebo_data_bayesian(
        self, *, bundle: StaggeredDifferenceInDifferencesResult
    ) -> pd.DataFrame:
        """Return Bayesian cohort-time placebo estimates with equal-tailed bounds."""
        pretreatment_positions = self._get_pretreatment_positions()
        pretreatment_data = self.data.iloc[pretreatment_positions]
        if len(pretreatment_data) == 0:
            return pd.DataFrame()

        hdi_prob = bundle.hdi_prob
        lower_pct = (1 - hdi_prob) / 2 * 100
        upper_pct = (1 + hdi_prob) / 2 * 100
        mu_draws = bundle.y_pred.isel(treated_units=0)
        y_observed = self._observed_outcome.to_numpy()
        tau_draws_pretreat = (y_observed - mu_draws.values)[
            :, :, pretreatment_positions
        ]

        att_gt_rows: list[dict[str, Any]] = []
        gt_groups = pretreatment_data.groupby(
            ["G", self.time_variable_name], observed=True
        ).indices
        for key, positions in gt_groups.items():
            g_val = key[0]
            t_val = key[1]
            tau_gt = tau_draws_pretreat[:, :, positions].mean(axis=2)
            att_gt_rows.append(
                {
                    "cohort": g_val,
                    "time": t_val,
                    "att": float(tau_gt.mean()),
                    "att_lower": float(np.percentile(tau_gt, lower_pct)),
                    "att_upper": float(np.percentile(tau_gt, upper_pct)),
                    "n_obs": len(positions),
                    "type": "placebo",
                }
            )
        return pd.DataFrame(att_gt_rows)

    def _get_group_time_placebo_data_ols(
        self, *, bundle: StaggeredDifferenceInDifferencesResult
    ) -> pd.DataFrame:
        """Return OLS cohort-time placebo residual estimates."""
        positions = self._get_pretreatment_positions()
        pretreatment_data = self.data.iloc[positions].copy()
        if len(pretreatment_data) == 0:
            return pd.DataFrame()

        y_hat0 = bundle.y_pred.mean(dim=["chain", "draw"]).isel(treated_units=0).values
        pretreatment_data["tau_hat"] = (
            self._observed_outcome.to_numpy()[positions] - y_hat0[positions]
        )
        att_gt = (
            pretreatment_data.groupby(["G", self.time_variable_name], observed=True)[
                "tau_hat"
            ]
            .agg(["mean", "std", "count"])
            .reset_index()
        )
        att_gt.columns = ["cohort", "time", "att", "att_std", "n_obs"]
        att_gt["type"] = "placebo"
        return att_gt

    def _make_group_time_axes(
        self,
        att_gt: pd.DataFrame,
        layout: Literal["facet", "overlay"],
        figsize: tuple[float, float] | None,
        sharex: bool,
        sharey: bool,
    ) -> tuple[plt.Figure, dict[Any, plt.Axes]]:
        """Create axes for cohort trajectory plots."""
        cohorts = list(att_gt["cohort"].drop_duplicates())
        if layout == "overlay":
            fig, ax = plt.subplots(
                1, 1, figsize=figsize or (10, 6), layout="constrained"
            )
            return fig, {"overlay": ax}
        if layout != "facet":
            raise ValueError("layout must be 'facet' or 'overlay'")

        fig_height = max(2.5 * len(cohorts), 3.0)
        fig, axes_arr = plt.subplots(
            len(cohorts),
            1,
            figsize=figsize or (10, fig_height),
            sharex=sharex,
            sharey=sharey,
            squeeze=False,
            layout="constrained",
        )
        return fig, {
            cohort: axes_arr[row_idx, 0] for row_idx, cohort in enumerate(cohorts)
        }

    def _event_time_plot_boundary(self) -> float:
        """Mark onset between periods on integer grids and at zero for fractional lags."""
        if self.data["event_time"].dropna().mod(1).ne(0).any():
            return 0.0
        return -0.5

    def _format_group_time_axis(
        self,
        ax: plt.Axes,
        cohort: Any | None,
        x_label: str,
        y_label: str,
        x_axis: Literal["event_time", "calendar_time"],
        treatment_time: Any,
    ) -> None:
        """Apply shared formatting for cohort trajectory axes."""
        ax.axhline(y=0, color="black", linestyle="--", linewidth=1, alpha=0.7)
        boundary = None
        if x_axis == "event_time":
            boundary = self._event_time_plot_boundary()
        elif cohort is not None:
            boundary = treatment_time
            if pd.api.types.is_timedelta64_dtype(self.data[self.time_variable_name]):
                boundary = pd.Timedelta(treatment_time) / pd.Timedelta(days=1)
            elif (
                pd.api.types.is_number(treatment_time)
                and float(treatment_time).is_integer()
            ):
                boundary = treatment_time + self._event_time_plot_boundary()
        if boundary is not None:
            ax.axvline(x=boundary, color="red", linestyle="-", linewidth=1, alpha=0.5)
        ax.set_xlabel(x_label, fontsize=12)
        ax.set_ylabel(y_label, fontsize=12)
        if cohort is None:
            ax.set_title("Staggered DiD Cohort Trajectories", fontsize=14)
        else:
            ax.set_title(f"Cohort {cohort}", fontsize=12)

    def _get_group_time_axis_label(
        self,
        x_label: str,
        layout: Literal["facet", "overlay"],
        sharex: bool,
        axis_index: int,
        n_axes: int,
    ) -> str:
        """Return an x-axis label only where it helps the figure."""
        if layout == "facet" and sharex and axis_index < n_axes - 1:
            return ""
        return x_label

    def _attach_stored_event_time(self, att_gt: pd.DataFrame) -> pd.DataFrame:
        """Use the period lag already stored on each cohort-time cell."""
        observed_lags = self.data.loc[self.data["event_time"].notna()]
        lags = (
            observed_lags.groupby(["G", self.time_variable_name], observed=True)[
                "event_time"
            ]
            .first()
            .rename_axis(["cohort", "time"])
            .reset_index()
        )
        return att_gt.drop(columns=["event_time"], errors="ignore").merge(
            lags, on=["cohort", "time"], how="left"
        )

    def _plot_group_time_segment(
        self,
        ax: plt.Axes,
        cohort_data: pd.DataFrame,
        x_col: str,
        line_type: Literal["placebo", "ATT"],
        color: str,
        label: str,
    ) -> None:
        """Plot one placebo or ATT segment for a cohort.

        Uncertainty rendering keys on which columns the aggregation produced:
        Equal-tailed bounds (``att_lower`` / ``att_upper``) draw a shaded band, sample
        dispersion (``att_std`` / ``n_obs``) draws 1.96-SE error bars, and
        bare point estimates draw a plain line.
        """
        if len(cohort_data) == 0:
            return

        marker = "s" if line_type == "placebo" else "o"
        linestyle = "--" if line_type == "placebo" else "-"
        if {"att_lower", "att_upper"}.issubset(cohort_data.columns):
            alpha = 0.15 if line_type == "placebo" else 0.2
            ax.plot(
                cohort_data[x_col],
                cohort_data["att"],
                marker=marker,
                linestyle=linestyle,
                color=color,
                label=label,
            )
            ax.fill_between(
                cohort_data[x_col],
                cohort_data["att_lower"],
                cohort_data["att_upper"],
                color=color,
                alpha=alpha,
            )
        elif {"att_std", "n_obs"}.issubset(cohort_data.columns):
            se = cohort_data["att_std"] / np.sqrt(cohort_data["n_obs"])
            ax.errorbar(
                cohort_data[x_col],
                cohort_data["att"],
                yerr=1.96 * se,
                fmt=f"{marker}{linestyle}",
                capsize=4,
                capthick=2,
                color=color,
                label=label,
            )
        else:
            ax.plot(
                cohort_data[x_col],
                cohort_data["att"],
                marker=marker,
                linestyle=linestyle,
                color=color,
                label=label,
            )

    def get_plot_data(
        self,
        *,
        group: Literal["prior", "posterior"] = "posterior",
        hdi_prob: float = HDI_PROB,
        response_type: Literal["expectation", "prediction"] = "expectation",
    ) -> pd.DataFrame:
        """Get event-time plotting data.

        Parameters
        ----------
        group : {"prior", "posterior"}, default "posterior"
            Which draw group to summarize. ``"prior"`` requires
            :meth:`sample_prior_predictive`; ``"posterior"`` requires
            :meth:`fit`.
        hdi_prob : float, optional
            Probability for the equal-tailed interval. Only used by models carrying
            draws; when it differs from the value stored on the result
            bundle, the intervals are recomputed. Defaults to
            :data:`~causalpy.constants.HDI_PROB` (currently 0.94).

        response_type : {"expectation", "prediction"}, default "expectation"
            Both options subtract untreated outcomes from fixed observations
            before aggregation. ``"expectation"`` subtracts expected outcomes.
            ``"prediction"`` subtracts predictive draws including observation
            noise. Existing column names are retained. The frame attributes
            record the quantity and interval. Stored ATT results and summaries
            remain expectation-based.

        Returns
        -------
        :class:`pandas.DataFrame`
            DataFrame with ``event_time`` and ``att`` columns plus
            ``att_lower`` / ``att_upper`` equal-tailed bounds (draw-carrying models)
            or ``att_std`` / ``n_obs`` dispersion columns (point estimates).
            Includes both pre-treatment (placebo) and post-treatment
            effects. Not cached on the experiment.
        """
        bundle = self._bundle_for_response(
            self._require_bundle(group),
            response_type=response_type,
            group=group,
            hdi_prob=hdi_prob,
        )
        # If there are no draws, or the requested hdi_prob matches what was
        # used during aggregation, return the pre-computed results
        stored_hdi_prob = bundle.hdi_prob
        with_uncertainty = "att_lower" in bundle.att_event_time.columns
        use_stored = not with_uncertainty or np.isclose(hdi_prob, stored_hdi_prob)
        metadata = response_metadata(
            response_type=response_type,
            group=group,
            quantity="predictive difference"
            if response_type == "prediction"
            else "expected difference",
            has_draws=with_uncertainty,
            ci_kind="eti",
            ci_prob=stored_hdi_prob if use_stored else hdi_prob,
        )
        if use_stored:
            frame = bundle.att_event_time.copy()
            frame.attrs.update(metadata)
            return frame

        # Recompute intervals with the requested hdi_prob
        lower_pct = (1 - hdi_prob) / 2 * 100
        upper_pct = (1 + hdi_prob) / 2 * 100

        # Get draws for mu
        mu_draws = bundle.y_pred.isel(treated_units=0)

        # Get observed y for all observations
        y_observed = self._observed_outcome.to_numpy()

        # Compute tau draws for all observations
        tau_draws_all = y_observed - mu_draws.values

        att_et_rows: list[dict] = []

        # Pre-treatment placebo effects (eventually-treated units, event_time < 0)
        pretreat_idx_positions = self._get_pretreatment_positions()
        pretreatment_data = self.data.iloc[pretreat_idx_positions]

        if len(pretreatment_data) > 0:
            tau_draws_pretreat = tau_draws_all[:, :, pretreat_idx_positions]
            event_time_pretreat = np.asarray(pretreatment_data["event_time"].values)

            event_times_pre = np.unique(
                event_time_pretreat[~np.isnan(event_time_pretreat)]
            )
            if self.event_window is not None:
                event_times_pre = event_times_pre[
                    (event_times_pre >= self.event_window[0])
                    & (event_times_pre <= self.event_window[1])
                ]

            for e in sorted(event_times_pre):
                e_mask = event_time_pretreat == e
                if e_mask.sum() == 0:
                    continue
                positions_arr = np.where(e_mask)[0]
                tau_e = tau_draws_pretreat[:, :, positions_arr].mean(axis=2)
                att_et_rows.append(
                    {
                        "event_time": _event_time_table_key(e),
                        "att": float(tau_e.mean()),
                        "att_lower": float(np.percentile(tau_e, lower_pct)),
                        "att_upper": float(np.percentile(tau_e, upper_pct)),
                        "n_obs": int(e_mask.sum()),
                    }
                )

        # Post-treatment effects (treated observations, event_time >= 0)
        _is_untreated = np.asarray(self.data["_is_untreated"].values, dtype=bool)
        treated_mask = ~_is_untreated
        treated_indices = np.where(treated_mask)[0]
        tau_draws_treated = tau_draws_all[:, :, treated_indices]

        treated_data = self.data[~self.data["_is_untreated"]].copy()
        event_time_treated = np.asarray(treated_data["event_time"].values)

        event_times_post = np.unique(event_time_treated[~np.isnan(event_time_treated)])
        if self.event_window is not None:
            event_times_post = event_times_post[
                (event_times_post >= self.event_window[0])
                & (event_times_post <= self.event_window[1])
            ]

        for e in sorted(event_times_post):
            positions_arr = self._eligible_event_positions(treated_data, e)
            if positions_arr.size == 0:
                continue
            tau_e = tau_draws_treated[:, :, positions_arr].mean(axis=2)
            att_et_rows.append(
                {
                    "event_time": _event_time_table_key(e),
                    "att": float(tau_e.mean()),
                    "att_lower": float(np.percentile(tau_e, lower_pct)),
                    "att_upper": float(np.percentile(tau_e, upper_pct)),
                    "n_obs": int(positions_arr.size),
                }
            )

        frame = self._mark_non_identified_att_rows(
            pd.DataFrame(
                att_et_rows,
                columns=["event_time", "att", "att_lower", "att_upper", "n_obs"],
            )
        )
        frame.attrs.update(metadata)
        return frame

    def _event_time_summary_frame(
        self,
        bundle: StaggeredDifferenceInDifferencesResult,
        *,
        hdi_prob: float,
    ) -> pd.DataFrame:
        """Recompute event-time ATT HDIs from the bundle's posterior draws.

        Plot aggregation stores equal-tailed bounds at ``bundle.hdi_prob``.
        ``effect_summary`` must not reprint those bounds: its interval is the
        highest-density interval of each event-time ATT at ``hdi_prob``.
        """
        from causalpy._arviz_compat import hdi_bounds

        mu_draws = bundle.y_pred.isel(treated_units=0)
        y_observed = self._observed_outcome.to_numpy()
        tau_draws_all = y_observed - mu_draws.values
        att_et_rows: list[dict] = []

        pretreat_idx_positions = self._get_pretreatment_positions()
        pretreatment_data = self.data.iloc[pretreat_idx_positions]
        if len(pretreatment_data) > 0:
            tau_draws_pretreat = tau_draws_all[:, :, pretreat_idx_positions]
            event_time_pretreat = np.asarray(pretreatment_data["event_time"].values)
            event_times_pre = np.unique(
                event_time_pretreat[~np.isnan(event_time_pretreat)]
            )
            if self.event_window is not None:
                event_times_pre = event_times_pre[
                    (event_times_pre >= self.event_window[0])
                    & (event_times_pre <= self.event_window[1])
                ]
            for event_time in sorted(event_times_pre):
                event_mask = event_time_pretreat == event_time
                tau_e = tau_draws_pretreat[:, :, np.where(event_mask)[0]].mean(axis=2)
                lower, upper = hdi_bounds(
                    tau_e, prob=hdi_prob, flatten_chains_draws=True
                )
                att_et_rows.append(
                    {
                        "event_time": _event_time_table_key(event_time),
                        "att": float(tau_e.mean()),
                        "att_lower": lower,
                        "att_upper": upper,
                        "n_obs": int(event_mask.sum()),
                    }
                )

        treated_indices = np.where(
            ~np.asarray(self.data["_is_untreated"].values, dtype=bool)
        )[0]
        tau_draws_treated = tau_draws_all[:, :, treated_indices]
        treated_data = self.data[~self.data["_is_untreated"]]
        event_time_treated = np.asarray(treated_data["event_time"].values)
        event_times_post = np.unique(event_time_treated[~np.isnan(event_time_treated)])
        if self.event_window is not None:
            event_times_post = event_times_post[
                (event_times_post >= self.event_window[0])
                & (event_times_post <= self.event_window[1])
            ]
        for event_time in sorted(event_times_post):
            positions = self._eligible_event_positions(treated_data, event_time)
            if positions.size == 0:
                continue
            tau_e = tau_draws_treated[:, :, positions].mean(axis=2)
            lower, upper = hdi_bounds(tau_e, prob=hdi_prob, flatten_chains_draws=True)
            att_et_rows.append(
                {
                    "event_time": _event_time_table_key(event_time),
                    "att": float(tau_e.mean()),
                    "att_lower": lower,
                    "att_upper": upper,
                    "n_obs": int(positions.size),
                }
            )

        return self._mark_non_identified_att_rows(
            pd.DataFrame(
                att_et_rows,
                columns=["event_time", "att", "att_lower", "att_upper", "n_obs"],
            )
        )

    def _identified_post_treatment_att_draws(
        self, bundle: StaggeredDifferenceInDifferencesResult
    ) -> np.ndarray | None:
        """Draw-wise unweighted mean of identified post-treatment event-time ATTs.

        The event window and identification mask match
        :meth:`_event_time_summary_frame`. Each returned value is one posterior
        draw of the average the effect-summary sentence reports, with shape
        ``(chain, draw)``. ``None`` when no identified post-treatment event
        time remains.
        """
        mu_draws = bundle.y_pred.isel(treated_units=0)
        tau_draws_all = self._observed_outcome.to_numpy() - mu_draws.values
        treated_indices = np.where(
            ~np.asarray(self.data["_is_untreated"].values, dtype=bool)
        )[0]
        tau_draws_treated = tau_draws_all[:, :, treated_indices]
        treated_data = self.data[~self.data["_is_untreated"]]
        event_time_treated = np.asarray(treated_data["event_time"].values)
        event_times_post = np.unique(event_time_treated[~np.isnan(event_time_treated)])
        if self.event_window is not None:
            event_times_post = event_times_post[
                (event_times_post >= self.event_window[0])
                & (event_times_post <= self.event_window[1])
            ]

        att_draws: list[np.ndarray] = []
        for event_time in sorted(event_times_post):
            if not self._is_event_time_att_identified(float(event_time)):
                continue
            positions = self._eligible_event_positions(treated_data, event_time)
            tau_e = tau_draws_treated[:, :, positions].mean(axis=2)
            att_draws.append(tau_e)
        if not att_draws:
            return None
        return np.mean(np.stack(att_draws, axis=0), axis=0)

    def effect_summary(
        self,
        *,
        group: Literal["prior", "posterior"] = "posterior",
        direction: Literal["increase", "decrease", "two-sided"] = "increase",
        alpha: float = 0.05,
        min_effect: float | None = None,
    ) -> EffectSummary:
        """
        Generate a decision-ready summary of causal effects for Staggered Difference-in-Differences.

        Parameters
        ----------
        group : {"prior", "posterior"}, default "posterior"
            Which draw group to summarize. ``"prior"`` requires
            :meth:`sample_prior_predictive` and produces prior-appropriate
            prose — a prior plausibility statement, not a causal estimate;
            ``"posterior"`` requires :meth:`fit`.
        direction : {"increase", "decrease", "two-sided"}, default="increase"
            Direction for tail probability calculation (PyMC only, ignored for OLS).
        alpha : float, default=0.05
            Significance level for HDI/CI intervals (1-alpha confidence level).
            Bayesian table rows are HDIs of each event-time ATT. The prose
            interval is the HDI of the unweighted mean of identified
            post-treatment event-time ATTs. Neither reuses ``result.hdi_prob``.
        min_effect : float, optional
            Region of Practical Equivalence (ROPE) threshold (PyMC only, ignored for OLS).

        Returns
        -------
        ~causalpy.reporting.EffectSummary
            Object with .table (DataFrame) and .text (str) attributes
        """
        # Resolve the requested group's bundle; the helper reads ATT tables
        # from it and frames prior-group prose as a plausibility check.
        bundle = self._require_bundle(group)
        from causalpy.reporting import _effect_summary_staggered_did

        return _effect_summary_staggered_did(
            self,
            bundle,
            group=group,
            direction=direction,
            alpha=alpha,
            min_effect=min_effect,
        )
