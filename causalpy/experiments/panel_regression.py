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
"""Panel Regression with Fixed Effects."""

import re
import warnings
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from patsy import ModelDesc, NAAction
from scipy import stats
from scipy.sparse import csr_matrix, hstack
from scipy.sparse.linalg import lsmr
from sklearn.base import RegressorMixin

from causalpy._arviz_compat import hdi_bound_arrays
from causalpy.constants import HDI_PROB
from causalpy.custom_exceptions import DataException
from causalpy.experiments._response_type import (
    check_response_type,
    quantity_for,
    response_metadata,
)
from causalpy.experiments.model_adapter import build_coords
from causalpy.formula_utils import build_formula_matrices
from causalpy.input_data import DataFrameLike, to_pandas
from causalpy.plot_utils import _plot_interval_band, has_posterior_draws
from causalpy.pymc_models import PyMCModel
from causalpy.reporting import EffectSummary

from ._results import ResultBundle
from .base import BaseExperiment


class _KeptRowNAAction(NAAction):
    """Record the positional rows Patsy keeps when it drops missing values."""

    def __init__(self) -> None:
        super().__init__()
        self.kept_rows: np.ndarray | None = None

    def handle_NA(self, values, is_NAs, origins):
        if is_NAs:
            dropped = np.zeros(is_NAs[0].shape[0], dtype=bool)
            for is_na in is_NAs:
                dropped |= np.asarray(is_na, dtype=bool)
            self.kept_rows = ~dropped
        return super().handle_NA(values, is_NAs, origins)

    def rows_for(self, data: pd.DataFrame, values: np.ndarray) -> np.ndarray:
        """Return a positional mask aligned with ``data`` for ``values``."""
        if self.kept_rows is not None:
            return self.kept_rows
        if len(values) == len(data):
            return np.ones(len(data), dtype=bool)
        raise ValueError(
            "Patsy dropped formula rows without reporting which rows were kept."
        )


def _group_means_vanished(
    frame: pd.DataFrame,
    data: pd.DataFrame,
    columns: list[int],
    group_vars: list[str],
) -> bool:
    """Whether each transformed column's group means are within tolerance."""
    # Judge each column against its swept variation so the decision is independent of predictor units.
    scale = np.max(np.abs(frame[columns].to_numpy(dtype=float)), axis=0)
    tolerance = 1e-12 * scale
    for group_var in group_vars:
        means = frame.groupby(data[group_var], observed=True)[columns].transform("mean")
        max_abs = np.max(np.abs(means.to_numpy(dtype=float)), axis=0)
        if np.any(max_abs > tolerance):
            return False
    return True


# LSMR stop codes that mean the least-squares residual was reached.
# 3, 6, and 7 stop on condition or the iteration cap before that residual.
_LSMR_WITHIN_REACHED = frozenset({0, 1, 2, 4, 5})


def _within_residual(
    values: np.ndarray,
    data: pd.DataFrame,
    columns: list[int],
    group_vars: list[str],
) -> np.ndarray:
    """Remove the span of the group indicators from the selected columns.

    The residual is orthogonal to every indicator of ``group_vars``. That is
    the within transform, and the fixed point of alternating demeaning, including
    when short spells make plain alternation slow.
    """
    n_rows = len(data)
    blocks = []
    for group_var in group_vars:
        codes, uniques = pd.factorize(data[group_var], sort=False)
        blocks.append(
            csr_matrix(
                (np.ones(n_rows, dtype=float), (np.arange(n_rows), codes)),
                shape=(n_rows, len(uniques)),
            )
        )
    design = hstack(blocks, format="csc")
    residual = np.array(values, copy=True)
    for column in columns:
        outcome = residual[:, column]
        fitted = lsmr(design, outcome, atol=1e-14, btol=1e-14, conlim=1e16)
        if fitted[1] not in _LSMR_WITHIN_REACHED:
            raise ValueError(
                "Two-way demeaning did not reach the within transform. "
                "The incomplete transform is not returned."
            )
        residual[:, column] = outcome - design @ fitted[0]
    return residual


class PanelRegression(BaseExperiment[ResultBundle]):
    """Panel regression with fixed effects estimation.

    Enables panel-aware visualization and diagnostics, with support for both
    unpooled dummy-variable and demeaned (de-meaned) fixed effects.

    Parameters
    ----------
    data : dataframe-like
        Panel data as any eager dataframe Narwhals supports, such as pandas,
        Polars, or PyArrow. Each row is an observation for a unit at a time
        period. Converted to pandas internally.
    formula : str
        A statistical model formula using patsy syntax. For the unpooled
        dummy-variable fixed-effects approach, include ``C(unit_var)`` (and
        optionally ``C(time_var)``) in the formula. For the demeaned
        transformation, do NOT include those ``C(...)`` terms; fixed effects
        are removed by transformation before fitting.
    unit_fe_variable : str
        Column name for the unit identifier (e.g., "state", "id", "country").
    time_fe_variable : str, optional
        Column name for the time identifier (e.g., "year", "wave", "period").
        If provided, time fixed effects will be included. Default is None.
    fe_method : {"dummies", "demeaned"}, default="dummies"
        Method for handling fixed effects:

        - "dummies": Use unpooled dummy-variable fixed effects
          (``C(unit)``/``C(time)`` in formula). Gets individual unit effect
          estimates but creates N-1 dummy columns. Best for small N.
        - "demeaned": Use demeaned (de-meaned) transformation. Scales to large N
          but doesn't directly estimate individual unit effects.
    model : PyMCModel or RegressorMixin, optional
        A PyMC (Bayesian) or sklearn (OLS) model. If None, a model must be provided.

    Attributes
    ----------
    n_units : int
        Number of unique units in the panel.
    n_periods : int or None
        Number of unique time periods (None if time_fe_variable not provided).
    fe_method : str
        The fixed effects method used ("dummies" or "demeaned").
    _group_means : dict
        Stored group means for recovering unit effects (demeaned method only).

    Notes
    -----
    **Estimate extraction**

    ``PanelRegression`` fits the formula after representing fixed effects with dummy variables or demeaning, but it does not select a treatment term or compute a single built-in causal effect. Any causal estimand is extracted from the fitted coefficient chosen by the analyst, and its interpretation depends on the formula and identification assumptions.

    The demeaned transformation (de-meaning by group) removes time-invariant
    confounders but also drops time-invariant covariates from the model. A
    covariate with no within-unit variation is collinear with dummy-variable
    unit fixed effects. That coefficient is reported as 0, matching the within
    estimator, and the unit effects absorb the level. For the ``"dummies"``
    approach (unpooled FE), individual unit effects can be extracted from the
    coefficients. For the demeaned approach, unit effects can be recovered
    post-hoc using the stored group means (``_group_means``), which are always
    computed from the original (pre-demeaning) data.

    This class does not yet implement hierarchical/partial-pooling fixed
    effects. Those semantics are intentionally kept out of scope here so
    ``fe_method="dummies"`` remains an accurate label for the current
    unpooled estimator.

    Two-way fixed effects (unit + time) control for both unit-specific and
    time-specific unobserved heterogeneity. This is the standard approach in
    difference-in-differences estimation.

    **Balanced vs unbalanced panels**: A panel is *balanced* when every unit
    is observed in every time period; otherwise it is *unbalanced* (e.g. unit
    entry/exit, missing waves). When both unit and time fixed effects are
    requested with ``fe_method="demeaned"``, the constructed formula columns
    are replaced by their two-way within residual. A balanced panel reaches
    that residual in one sweep of unit-then-time demeaning. An unbalanced
    panel uses the residual orthogonal to the unit and time indicators, the
    fixed point of alternating demeaning, including short entry/exit spells.
    The interaction ``treatment:x`` is the within transform of the product,
    not the product of the within-transformed factors.

    **Lazy lifecycle**

    Construction only validates inputs and builds the design matrices — no
    sampling happens. Call :meth:`fit` to draw posterior samples (and
    optionally :meth:`sample_prior_predictive` first for a prior predictive
    check); every method that reads draws raises
    :class:`~causalpy.custom_exceptions.GroupNotSampledException` until you
    do.

    Examples
    --------
    Small panel with dummy variables:

    >>> import causalpy as cp
    >>> import pandas as pd
    >>> # Create small panel: 10 units, 20 time periods
    >>> np.random.seed(42)
    >>> units = [f"unit_{i}" for i in range(10)]
    >>> periods = range(20)
    >>> data = pd.DataFrame(
    ...     [
    ...         {
    ...             "unit": u,
    ...             "time": t,
    ...             "treatment": int(t >= 10 and u in units[:5]),
    ...             "x1": np.random.randn(),
    ...             "y": np.random.randn(),
    ...         }
    ...         for u in units
    ...         for t in periods
    ...     ]
    ... )
    >>> result = cp.PanelRegression(
    ...     data=data,
    ...     formula="y ~ C(unit) + C(time) + treatment + x1",
    ...     unit_fe_variable="unit",
    ...     time_fe_variable="time",
    ...     fe_method="dummies",
    ...     model=cp.pymc_models.LinearRegression(
    ...         sample_kwargs={"random_seed": 42, "progressbar": False, "cores": 1}
    ...     ),
    ... ).fit()

    Large panel with demeaned transformation:

    >>> # Create larger panel: 1000 units, 10 time periods
    >>> np.random.seed(42)
    >>> units = [f"unit_{i}" for i in range(1000)]
    >>> periods = range(10)
    >>> data = pd.DataFrame(
    ...     [
    ...         {
    ...             "unit": u,
    ...             "time": t,
    ...             "treatment": int(t >= 5),
    ...             "x1": np.random.randn(),
    ...             "y": np.random.randn(),
    ...         }
    ...         for u in units
    ...         for t in periods
    ...     ]
    ... )
    >>> result = cp.PanelRegression(
    ...     data=data,
    ...     formula="y ~ treatment + x1",  # No C(unit) needed
    ...     unit_fe_variable="unit",
    ...     time_fe_variable="time",
    ...     fe_method="demeaned",
    ...     model=cp.pymc_models.LinearRegression(
    ...         sample_kwargs={"random_seed": 42, "progressbar": False, "cores": 1}
    ...     ),
    ... ).fit()
    """

    supports_ols = True
    supports_bayes = True
    # PanelRegression stores no result bundle; fitted state is keyed off the
    # backend and every draw-reading method guards via _resolve_group.
    _supports_results = False

    def __init__(
        self,
        data: DataFrameLike,
        formula: str,
        unit_fe_variable: str,
        time_fe_variable: str | None = None,
        fe_method: Literal["dummies", "demeaned"] = "dummies",
        model: PyMCModel | RegressorMixin | None = None,
    ) -> None:
        super().__init__(model=model)

        # to_pandas returns a copy, so this rename lands on ours, not the caller's dataframe.
        pandas_data = to_pandas(data)
        pandas_data.index.name = "obs_ind"
        self.data = pandas_data
        self.expt_type = "Panel Regression"
        self.formula = formula
        self.unit_fe_variable = unit_fe_variable
        self.time_fe_variable = time_fe_variable
        self.fe_method = fe_method

        # Store a copy of original data for recovering group means in demeaned
        # transformation.  Other experiment classes don't need this because
        # they don't demean the data before fitting.
        self._original_data = pandas_data.copy()

        self._group_means: dict[str, pd.DataFrame] = {}

        # Pipeline (matches pattern of other experiment classes)
        self.input_validation()

        # Store panel dimensions (after validation confirms columns exist)
        self.n_units = pandas_data[unit_fe_variable].nunique()
        self.n_periods = (
            pandas_data[time_fe_variable].nunique() if time_fe_variable else None
        )
        self._build_design_matrices()
        self._prepare_data()

    def input_validation(self) -> None:
        """Validate input parameters."""
        if self.unit_fe_variable not in self.data.columns:
            raise DataException(
                f"unit_fe_variable '{self.unit_fe_variable}' not found in data columns"
            )

        if self.time_fe_variable and self.time_fe_variable not in self.data.columns:
            raise DataException(
                f"time_fe_variable '{self.time_fe_variable}' not found in data columns"
            )

        for variable in (self.unit_fe_variable, self.time_fe_variable):
            if variable is not None and self.data[variable].isna().any():
                raise DataException(
                    f"Fixed-effect variable '{variable}' must not contain missing values"
                )

        if self.fe_method not in ["dummies", "demeaned"]:
            raise ValueError(
                "fe_method must be 'dummies' (unpooled fixed effects) or 'demeaned'"
            )

        if self.fe_method == "demeaned":
            rhs_terms = ModelDesc.from_formula(self.formula).rhs_termlist
            for variable, effect_type in (
                (self.unit_fe_variable, "unit"),
                (self.time_fe_variable, "time"),
            ):
                if variable and any(
                    len(term.factors) == 1
                    and self._is_fe_factor(term.factors[0].name(), variable)
                    for term in rhs_terms
                ):
                    raise ValueError(
                        f"When using fe_method='demeaned', do not include C({variable}) "
                        f"in the formula. The demeaned transformation handles {effect_type} "
                        "fixed effects automatically."
                    )

    @staticmethod
    def _is_fe_factor(factor_name: str, variable: str) -> bool:
        """Whether a Patsy factor categorically encodes the given variable.

        ``C(variable)`` and ``C(Q("variable"))`` (either quote) are the same
        factor. A spaced column name has no other Patsy form. Whitespace and a
        coding option such as ``Treatment`` do not make it a different factor.
        """
        escaped = re.escape(variable)
        quoted = r"Q\(\s*(['\"])" + escaped + r"\1\s*\)"
        return (
            re.match(
                rf"^C\(\s*(?:{escaped}|{quoted})\s*(?:,|\))",
                factor_name,
            )
            is not None
        )

    def _get_fe_labels(self, variable: str) -> list[str]:
        """Return labels belonging to the variable's plain fixed-effect term."""
        labels: list[str] = []
        for term in self._x_design_info.terms:
            if len(term.factors) == 1 and self._is_fe_factor(
                term.factors[0].name(), variable
            ):
                labels.extend(self.labels[self._x_design_info.term_slices[term]])
        return labels

    def _build_design_matrices(self) -> None:
        """Build design matrices from formula and data using patsy.

        For ``fe_method="demeaned"`` the formula is evaluated on the raw
        columns, then the outcome and each constructed regressor — except the
        intercept — are demeaned by the requested groups. Unit effects alone
        take one pass. Unit and time effects use the two-way within residual:
        one sweep when the panel is balanced, and the residual orthogonal to
        the unit and time indicators otherwise. That is the within transform of
        the formula. Demeaning the raw columns first would make ``treatment:x``
        the product of demeaned factors, which is not the dummy-variable
        within estimator of the same formula.

        Patsy drops rows with a missing value in a used formula column before
        the matrices are returned. The within transform uses those retained
        rows and their unit and time labels. It does not reattach the full
        frame index.
        """
        data = self._original_data.copy()
        if self.fe_method == "demeaned":
            # Patsy would otherwise treat a boolean treatment as a categorical
            # factor. The previous demean path cast those columns to float so
            # the formula column keeps the raw column name.
            for column in self._numeric_columns_for_group_means():
                if pd.api.types.is_bool_dtype(data[column]):
                    data[column] = data[column].astype(float)
        kept_rows = _KeptRowNAAction()
        y, X = build_formula_matrices(self.formula, data, NA_action=kept_rows)
        self.outcome_variable_name = y.design_info.column_names[0]
        self._y_design_info = y.design_info
        self._x_design_info = X.design_info
        self.labels = X.design_info.column_names
        y_values = np.asarray(y, dtype=float)
        x_values = np.asarray(X, dtype=float)
        if self.fe_method == "demeaned":
            group_vars = [self.unit_fe_variable]
            if self.time_fe_variable:
                group_vars.append(self.time_fe_variable)
            for group_var in group_vars:
                self._record_original_group_means(group_var)
            retained = data.iloc[kept_rows.rows_for(data, y_values)]
            y_values = self._sequential_within(y_values, retained, group_vars)
            x_values = self._sequential_within(
                x_values,
                retained,
                group_vars,
                skip_columns=self._intercept_column_mask(X.design_info),
            )
        if self.fe_method == "dummies":
            x_values = self._absorb_exact_time_invariant_covariates(
                x_values, data.iloc[kept_rows.rows_for(data, y_values)]
            )
        self._y_raw, self._X_raw = y_values, x_values

    def _absorb_exact_time_invariant_covariates(
        self, design: np.ndarray, retained: pd.DataFrame
    ) -> np.ndarray:
        """Zero exact within-unit constants on the dummy-variable path.

        A column that does not change inside a unit is collinear with the unit
        dummies. Least squares otherwise splits that unit level into the
        covariate and reports a nonzero treatment where the within estimator is
        0. Zeroing the column reports that estimate and warns. A column that
        changes inside any unit is left unchanged.
        """
        units = np.asarray(retained[self.unit_fe_variable])
        if len(units) != len(design):
            return design
        protected = set(self._get_fe_labels(self.unit_fe_variable))
        if not protected:
            return design
        if self.time_fe_variable:
            protected.update(self._get_fe_labels(self.time_fe_variable))
        absorbed: list[str] = []
        design = np.array(design, dtype=float, copy=True)
        for index, label in enumerate(self.labels):
            if label in protected or label == "Intercept":
                continue
            if self._column_varies_within_unit(design[:, index], units):
                continue
            design[:, index] = 0.0
            absorbed.append(label)
        if absorbed:
            warnings.warn(
                "Covariate(s) "
                f"{absorbed} have no within-unit variation and are collinear "
                "with the unit fixed effects. The coefficient is reported as 0, "
                "matching the within estimate, and the unit effects absorb the level.",
                UserWarning,
                stacklevel=4,
            )
        return design

    @staticmethod
    def _column_varies_within_unit(column: np.ndarray, units: np.ndarray) -> bool:
        """Whether ``column`` changes inside any unit."""
        values = np.asarray(column, dtype=float)
        if len(values) == 0 or not np.isfinite(values).all():
            return True
        grouped = pd.Series(values).groupby(np.asarray(units), observed=True)
        within_range = grouped.transform("max") - grouped.transform("min")
        return bool(np.any(within_range.to_numpy(dtype=float) != 0.0))

    def _prepare_data(self) -> None:
        """Bundle design matrices into an ``xr.Dataset``."""
        n = self._X_raw.shape[0]
        self.design = self._build_design_dataset(
            self._X_raw,
            self._y_raw,
            obs_ind=np.arange(n),
            coeffs=self.labels,
        )
        del self._X_raw, self._y_raw

    def _fit_inputs(self) -> tuple[Any, Any, dict[str, Any] | None]:
        """Return the design matrices and coordinates for build."""
        X = self.design["X"]
        return (
            X,
            self.design["y"],
            build_coords(self.labels, X.shape[0]),
        )

    def _numeric_columns_for_group_means(self) -> list[str]:
        """Return original numeric columns whose group means are stored.

        Group variables are excluded. Boolean columns are included so a
        boolean treatment still has a recoverable group mean.
        """
        numeric_cols = [
            column
            for column, dtype in self._original_data.dtypes.items()
            if isinstance(column, str)
            and (
                pd.api.types.is_numeric_dtype(dtype)
                or pd.api.types.is_bool_dtype(dtype)
            )
        ]
        excluded = {self.unit_fe_variable}
        if self.time_fe_variable:
            excluded.add(self.time_fe_variable)
        return [column for column in numeric_cols if column not in excluded]

    def _record_original_group_means(self, group_var: str) -> None:
        """Store group means from the original data, once per grouping variable."""
        if group_var in self._group_means:
            return
        numeric_cols = self._numeric_columns_for_group_means()
        self._group_means[group_var] = self._original_data.groupby(
            group_var, observed=True
        )[numeric_cols].mean()

    @staticmethod
    def _intercept_column_mask(design_info: Any) -> np.ndarray:
        """Mark Patsy intercept columns, which the within transform must keep."""
        mask = np.zeros(len(design_info.column_names), dtype=bool)
        for term, column_slice in design_info.term_slices.items():
            if len(term.factors) == 0:
                mask[column_slice] = True
        return mask

    def _sequential_within(
        self,
        values: np.ndarray,
        data: pd.DataFrame,
        group_vars: list[str],
        skip_columns: np.ndarray | None = None,
    ) -> np.ndarray:
        """Demean columns by each group variable in order.

        One grouping variable is the within transform, including on an
        unbalanced panel. Two grouping variables reach the two-way within
        residual: one sweep when the panel is balanced, and the residual
        orthogonal to both sets of group indicators otherwise.
        """
        values = np.asarray(values, dtype=float)
        squeeze = values.ndim == 1
        values = values.reshape(-1, 1) if squeeze else np.array(values, copy=True)
        keep = np.ones(values.shape[1], dtype=bool)
        if skip_columns is not None:
            keep = ~np.asarray(skip_columns, dtype=bool)
        frame = pd.DataFrame(values, index=data.index)
        columns = [
            column for column, use in zip(frame.columns, keep, strict=True) if use
        ]
        if columns:
            for index, group_var in enumerate(group_vars):
                grouped = frame.groupby(data[group_var], observed=True)[columns]
                demeaned = frame[columns] - grouped.transform("mean")
                if index == 0 and len(group_vars) > 1:
                    # Repeated values can round when averaged. Keep exactly absorbed unit-level columns at zero.
                    original = frame[columns]
                    absorbed = original.eq(grouped.transform("first")).all() & (
                        np.isfinite(original).all()
                    )
                    demeaned.loc[:, absorbed] = 0.0
                frame[columns] = demeaned
        transformed = frame.to_numpy(dtype=float)
        if (
            columns
            and len(group_vars) > 1
            and not _group_means_vanished(frame, data, columns, group_vars)
        ):
            # Each sweep already subtracts components in the indicator span.
            transformed = _within_residual(transformed, data, columns, group_vars)
        if squeeze:
            return transformed.reshape(-1)
        return transformed

    def _get_non_fe_labels(self) -> list[str]:
        """Return coefficient labels with FE dummy names filtered out.

        For ``fe_method="dummies"`` this removes all ``C(unit_fe_variable)``
        and ``C(time_fe_variable)`` labels.  For ``fe_method="demeaned"`` it
        returns all labels unchanged (there are no dummy columns).
        """
        coeff_labels = self.labels.copy()
        if self.fe_method == "dummies":
            fe_labels = set(self._get_fe_labels(self.unit_fe_variable))
            if self.time_fe_variable:
                fe_labels.update(self._get_fe_labels(self.time_fe_variable))
            coeff_labels = [label for label in coeff_labels if label not in fe_labels]
        return coeff_labels

    def summary(self, round_to: int | None = None) -> None:
        """Print a summary of the panel regression results.

        Parameters
        ----------
        round_to : int, optional
            Number of significant figures to round to. Defaults to None,
            in which case 2 significant figures are used.

        Raises
        ------
        GroupNotSampledException
            If the experiment has not been fitted yet.
        """
        self._resolve_group("posterior")
        print(f"\n{self.expt_type}")
        print("=" * 60)
        print(f"Units: {self.n_units} ({self.unit_fe_variable})")
        if self.n_periods:
            print(f"Periods: {self.n_periods} ({self.time_fe_variable})")
        print(f"FE method: {self.fe_method}")
        print(f"Observations: {self.design['X'].shape[0]}")
        print("=" * 60)

        coeff_labels = self._get_non_fe_labels()

        if self.fe_method == "dummies" and len(coeff_labels) < len(self.labels):
            n_hidden = len(self.labels) - len(coeff_labels)
            print(
                f"\nNote: {n_hidden} fixed effect coefficients not shown "
                "(use print_coefficients() to see all)"
            )

        print("\nModel Coefficients:")
        self._model_backend.print_coefficients(coeff_labels, round_to)

    def effect_summary(
        self,
        *,
        group: Literal["prior", "posterior"] = "posterior",
        window: Literal["post"] | tuple | slice = "post",
        direction: Literal["increase", "decrease", "two-sided"] = "increase",
        alpha: float = 0.05,
        cumulative: bool = True,
        relative: bool = True,
        min_effect: float | None = None,
        treated_unit: str | None = None,
        period: Literal["intervention", "post", "comparison"] | None = None,
        prefix: str = "Post-period",
    ) -> EffectSummary:
        """Generate a decision-ready summary of causal effects.

        .. note::
            ``effect_summary()`` is not yet implemented for
            ``PanelRegression``.  Panel fixed-effects models estimate
            regression coefficients rather than time-varying causal impacts,
            so the standard ITS/SC-style effect summary does not directly
            apply.  Use :meth:`summary` for coefficient-level inference.

        Parameters
        ----------
        group : {"prior", "posterior"}, default "posterior"
            Which draw group to summarize. Accepted for API parity with the
            other experiments; ``PanelRegression`` implements no effect
            summary for either group.
        window : str, tuple, or slice, default "post"
            Time window for analysis (placeholder; not consumed).
        direction : {"increase", "decrease", "two-sided"}, default "increase"
            Direction for tail probability calculation.
        alpha : float, default 0.05
            Significance level for HDI/CI intervals.
        cumulative : bool, default True
            Whether to include cumulative effect statistics.
        relative : bool, default True
            Whether to include relative effect statistics.
        min_effect : float, optional
            Region of Practical Equivalence (ROPE) threshold.
        treated_unit : str, optional
            Treated unit selector for multi-unit experiments.
        period : {"intervention", "post", "comparison"}, optional
            Period selector for three-period designs.
        prefix : str, default "Post-period"
            Prefix for prose generation.

        Raises
        ------
        NotImplementedError
            Always raised; this method is a placeholder for future work.
        """
        raise NotImplementedError(
            "effect_summary() is not yet implemented for PanelRegression. "
            "Panel fixed-effects models estimate regression coefficients rather "
            "than time-varying causal impacts. Use summary() for coefficient-level "
            "inference."
        )

    def plot(
        self,
        *,
        group: Literal["prior", "posterior"] = "posterior",
        hdi_prob: float = HDI_PROB,
        response_type: Literal["expectation", "prediction"] = "expectation",
        show: bool = True,
        legend_kwargs: dict[str, Any] | None = None,
    ) -> tuple[plt.Figure, plt.Axes]:
        """Plot the panel regression coefficients.

        Bayesian models render a forest plot with HDI intervals; OLS models
        render a bar plot of point estimates. To plot only a subset of
        coefficients (or to customise the figure size), call
        :meth:`plot_coefficients` directly.

        Parameters
        ----------
        group : {"prior", "posterior"}, default "posterior"
            Draw group to render. ``"posterior"`` (default) plots
            coefficient draws after :meth:`fit`; ``"prior"`` plots the
            coefficient draws implied by the prior phase and requires
            :meth:`sample_prior_predictive` first — on backends without a
            prior phase that call raises
            :class:`~causalpy.custom_exceptions.PriorPredictiveNotSupportedException`.
        hdi_prob : float
            Probability mass of the highest density interval drawn around
            each posterior coefficient. Must be in ``(0, 1]``. Ignored for
            OLS models. Defaults to :data:`~causalpy.constants.HDI_PROB`
            (currently 0.94).
        response_type : {"expectation", "prediction"}, default "expectation"
            This coefficient-only view rejects ``"prediction"``. For outcome
            predictions use :meth:`get_plot_data` or :meth:`plot_trajectories`.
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
        ax : :class:`~matplotlib.axes.Axes`
            The axes object containing the coefficient plot.
        """
        if check_response_type(response_type) == "prediction":
            raise ValueError(
                "PanelRegression.plot() shows coefficients, not outcomes. "
                "Use get_plot_data(response_type='prediction') or "
                "plot_trajectories(interval_type='predictive') for noisy outcomes."
            )
        return self._render_plot(
            show=show,
            legend_kwargs=legend_kwargs,
            group=group,
            hdi_prob=hdi_prob,
        )

    def _plot(
        self,
        *,
        group: Literal["prior", "posterior"] = "posterior",
        hdi_prob: float = HDI_PROB,
        **kwargs: Any,
    ) -> tuple[plt.Figure, plt.Axes]:
        """Create coefficient plot.

        Bayesian models render a forest plot with HDI intervals; point-estimate
        models render a bar plot of coefficient values.

        ``PanelRegression`` consumes no result bundle (``_supports_results``
        is ``False``); the requested *group* selects which coefficient
        draws are rendered instead of being guessed.

        Parameters
        ----------
        group : {"prior", "posterior"}, default "posterior"
            Draw group whose coefficient draws are rendered.
        hdi_prob : float, optional
            Probability mass of the highest density interval drawn around each
            posterior coefficient. Must be in ``(0, 1]``. Ignored for
            point-estimate models. Defaults to
            :data:`~causalpy.constants.HDI_PROB` (currently 0.94).

        Returns
        -------
        tuple of :class:`~matplotlib.figure.Figure` and :class:`~matplotlib.axes.Axes`
            Figure and axes objects
        """
        return self._plot_coefficients_internal(hdi_prob=hdi_prob, group=group)

    def _plot_coefficients_internal(
        self,
        var_names: list[str] | None = None,
        hdi_prob: float = HDI_PROB,
        *,
        group: Literal["prior", "posterior"] = "posterior",
    ) -> tuple[plt.Figure, plt.Axes]:
        """Internal method to create coefficient plot.

        Parameters
        ----------
        var_names : list[str], optional
            Specific coefficient names to plot.  If ``None``, plots all
            non-FE coefficients (as determined by ``_get_non_fe_labels``).
        hdi_prob : float
            Probability mass for the HDI interval when plotting Bayesian
            coefficients. Must be in (0, 1). Defaults to
            :data:`~causalpy.constants.HDI_PROB` (currently 0.94).
        group : {"prior", "posterior"}, default "posterior"
            Draw group whose coefficients are rendered.

        Raises
        ------
        GroupNotSampledException
            If the requested draw group has not been sampled.
        """
        self._resolve_group(group)
        if not 0 < hdi_prob < 1:
            raise ValueError("hdi_prob must be between 0 and 1")

        coeff_names = var_names if var_names is not None else self._get_non_fe_labels()
        if not coeff_names:
            raise ValueError("var_names must contain at least one coefficient")

        coefficients = self._model_backend.coefficients(group=group).sel(
            coeffs=coeff_names
        )
        if "treated_units" in coefficients.dims:
            if coefficients.sizes["treated_units"] != 1:
                raise ValueError(
                    "Panel coefficient plots require exactly one outcome unit."
                )
            coefficients = coefficients.isel(treated_units=0, drop=True)
        with_uncertainty = coefficients.sizes["chain"] * coefficients.sizes["draw"] > 1
        if with_uncertainty:
            means = np.asarray(
                coefficients.mean(dim=["chain", "draw"]).values,
                dtype=float,
            )
            lower, upper = hdi_bound_arrays(
                coefficients,
                prob=hdi_prob,
                dim=["chain", "draw"],
            )
            y_pos = np.arange(len(coeff_names))
            fig, ax = plt.subplots(figsize=(10, max(4, len(coeff_names) * 0.5)))
            ax.hlines(y_pos, lower, upper, color="C0")
            ax.plot(means, y_pos, "o", color="C0")
            ax.set_yticks(y_pos)
            ax.set_yticklabels(coeff_names)
            ax.axvline(x=0, color="black", linestyle="--", linewidth=0.8)
            ax.set_xlabel("Coefficient Value")
            ax.set_title(f"Model Coefficients with {hdi_prob:.0%} HDI")
        else:
            coefs = coefficients.mean(("chain", "draw")).values
            fig, ax = plt.subplots(figsize=(10, max(4, len(coeff_names) * 0.5)))
            y_pos = np.arange(len(coeff_names))
            ax.barh(y_pos, coefs)
            ax.set_yticks(y_pos)
            ax.set_yticklabels(coeff_names)
            ax.axvline(x=0, color="black", linestyle="--", linewidth=0.8)
            ax.set_xlabel("Coefficient Value")
            ax.set_title("Model Coefficients")

        plt.tight_layout()
        return fig, ax

    def get_plot_data(
        self,
        *,
        group: Literal["prior", "posterior"] = "posterior",
        response_type: Literal["expectation", "prediction"] = "expectation",
    ) -> pd.DataFrame:
        """Get fitted expectation or predictive outcomes from the requested draw group.

        Bayesian models additionally return ``y_fitted_lower`` /
        ``y_fitted_upper`` 95% credible-interval columns.

        Parameters
        ----------
        group : {"prior", "posterior"}, default "posterior"
            Draw group used for outcomes and credible intervals.
        response_type : {"expectation", "prediction"}, default "expectation"
            ``"expectation"`` returns conditional means; ``"prediction"``
            returns observation-level draws including noise. Both retain the
            existing 95% equal-tailed bounds. Point-estimate backends reject
            ``"prediction"``. Coefficient estimates and summaries are unchanged.

        Returns
        -------
        :class:`pandas.DataFrame`
            DataFrame with fitted values (and credible intervals when the
            model carries draws). The attributes record the selected target
            and interval. For ``fe_method="demeaned"``, the values are on the
            within-transformed outcome scale. A single Bayesian draw has
            equal lower and upper bounds.

        Raises
        ------
        GroupNotSampledException
            If the requested draw group has not been sampled.
        """
        self._resolve_group(group)
        columns: dict[str, Any] = {"y_actual": self.design["y"].values.flatten()}

        predictions = self._model_backend.predict_response(
            X=self.design["X"], quantity=quantity_for(response_type), group=group
        )
        columns["y_fitted"] = predictions.mean(dim=["chain", "draw"]).values.flatten()
        with_bounds = self._model_backend.is_bayesian or has_posterior_draws(
            predictions
        )
        if with_bounds:
            columns["y_fitted_lower"] = predictions.quantile(
                0.025, dim=["chain", "draw"]
            ).values.flatten()
            columns["y_fitted_upper"] = predictions.quantile(
                0.975, dim=["chain", "draw"]
            ).values.flatten()
        columns[self.unit_fe_variable] = self.data[self.unit_fe_variable].values

        plot_data = pd.DataFrame(columns)

        if self.time_fe_variable:
            plot_data[self.time_fe_variable] = self.data[self.time_fe_variable].values

        plot_data.attrs.update(
            response_metadata(
                response_type=response_type,
                group=group,
                quantity="predictive outcome"
                if response_type == "prediction"
                else "expected outcome",
                has_draws=with_bounds,
                ci_kind="eti",
                ci_prob=0.95,
            ),
            outcome_scale="within-transformed"
            if self.fe_method == "demeaned"
            else "response",
        )
        return plot_data

    def plot_coefficients(
        self, var_names: list[str] | None = None, hdi_prob: float = HDI_PROB
    ) -> tuple[plt.Figure, plt.Axes]:
        """Plot coefficient estimates with credible/confidence intervals.

        Automatically filters out fixed effect dummy coefficients to show only
        the treatment and control covariates.

        Parameters
        ----------
        var_names : list[str], optional
            Specific coefficient names to plot.  Names must match the patsy
            design-matrix labels (e.g. ``"treatment"``, ``"x1"``).
            If ``None``, plots all non-FE coefficients.
        hdi_prob : float
            Probability mass for the HDI interval when plotting Bayesian
            coefficients. Must be in (0, 1). Ignored for OLS models.
            Defaults to :data:`~causalpy.constants.HDI_PROB` (currently 0.94).

        Returns
        -------
        tuple of :class:`~matplotlib.figure.Figure` and :class:`~matplotlib.axes.Axes`
            Figure and axes objects

        Raises
        ------
        ValueError
            If ``var_names`` is empty or ``hdi_prob`` is outside ``(0, 1)``.
        """
        return self._plot_coefficients_internal(var_names=var_names, hdi_prob=hdi_prob)

    def plot_unit_effects(
        self, highlight: list[str] | None = None, label_extreme: int = 0
    ) -> tuple[plt.Figure, plt.Axes]:
        """Plot distribution of unit fixed effects.

        Only available with fe_method="dummies". Shows histogram of estimated
        unit-specific intercepts.

        Parameters
        ----------
        highlight : list[str], optional
            List of unit IDs to highlight on the distribution.
        label_extreme : int, default=0
            Number of extreme units to label (top N + bottom N).

        Returns
        -------
        tuple of :class:`~matplotlib.figure.Figure` and :class:`~matplotlib.axes.Axes`
            Figure and axes objects

        Raises
        ------
        ValueError
            If fe_method is not "dummies"
        GroupNotSampledException
            If the experiment has not been fitted yet.
        """
        self._resolve_group("posterior")
        if self.fe_method != "dummies":
            raise ValueError(
                "plot_unit_effects() only available with fe_method='dummies'. "
                "Use demeaned transformation for large panels."
            )

        # Extract unit fixed effects from coefficients
        unit_fe_names = self._get_fe_labels(self.unit_fe_variable)

        if not unit_fe_names:
            raise ValueError("No unit fixed effects found in model coefficients")

        fig, ax = plt.subplots(figsize=(10, 6))

        coefficients = self._model_backend.coefficients().sel(coeffs=unit_fe_names)
        with_uncertainty = coefficients.sizes["chain"] * coefficients.sizes["draw"] > 1
        if "treated_units" in coefficients.dims:
            if coefficients.sizes["treated_units"] != 1:
                raise ValueError(
                    "Panel unit-effect plots require exactly one outcome unit."
                )
            coefficients = coefficients.isel(treated_units=0, drop=True)
        fe_means = coefficients.mean(("chain", "draw")).values
        ax.hist(fe_means, bins=min(30, max(1, len(fe_means) // 2)), edgecolor="black")
        if with_uncertainty:
            ax.set_xlabel("Unit Fixed Effect (Posterior Mean)")
        else:
            ax.set_xlabel("Unit Fixed Effect")

        ax.set_ylabel("Count")
        ax.set_title(f"Distribution of Unit Fixed Effects (N={self.n_units})")
        plt.tight_layout()

        return fig, ax

    def plot_trajectories(
        self,
        units: list[str] | None = None,
        n_sample: int = 10,
        select: Literal["random", "extreme", "high_variance"] = "random",
        show_mean: bool = True,
        hdi_prob: float = HDI_PROB,
        interval_type: Literal["mean", "predictive"] = "mean",
        *,
        group: Literal["prior", "posterior"] = "posterior",
    ) -> tuple[plt.Figure, np.ndarray]:
        """Plot unit-level time series trajectories.

        Shows actual vs fitted values for selected units over time. Useful for
        visualizing within-unit model fit and identifying problematic units.

        Parameters
        ----------
        units : list[str], optional
            Specific unit IDs to plot. If provided, ignores n_sample and select.
        n_sample : int, default=10
            Number of units to sample if units not specified.
        select : {"random", "extreme", "high_variance"}, default="random"
            Method for selecting units:

            - "random": Random sample of units
            - "extreme": Units with largest positive and negative effects
            - "high_variance": Units with most within-unit variation
        show_mean : bool, default=True
            Whether to show the overall mean trajectory.
        hdi_prob : float
            Probability mass for the HDI credible interval (Bayesian models
            only). Defaults to :data:`~causalpy.constants.HDI_PROB`
            (currently 0.94). Common alternative values are 0.89 or 0.5.
        interval_type : {"mean", "predictive"}, default="mean"
            Which uncertainty interval to show for Bayesian models:

            - "mean": HDI of the requested group's ``mu``
              (uncertainty in expected value)
            - "predictive": HDI of its predictive ``y_hat``
              (includes observation noise). Backends without observation-level
              draws reject this request, matching :meth:`get_plot_data`.
        group : {"prior", "posterior"}, default "posterior"
            Draw group used for expected and predictive trajectories.

        Returns
        -------
        tuple of :class:`~matplotlib.figure.Figure` and :class:`~numpy.ndarray`
            Figure and array of axes objects

        Raises
        ------
        ValueError
            If time_fe_variable is not provided (cannot plot trajectories without time)
        GroupNotSampledException
            If the requested draw group has not been sampled.
        """
        self._resolve_group(group)
        if self.time_fe_variable is None:
            raise ValueError(
                "plot_trajectories() requires time_fe_variable to be specified"
            )
        if interval_type not in {"mean", "predictive"}:
            raise ValueError("interval_type must be 'mean' or 'predictive'")

        if (
            interval_type == "predictive"
            and not self._model_backend.supports_observation_noise
        ):
            raise ValueError(
                "interval_type='predictive' requires observation-noise draws; "
                "this backend supports expectation trajectories only."
            )

        # This existing view retains its stored in-sample draws. The native
        # idata branch stays isolated here; capability rejection uses the adapter.
        is_bayesian = self._model_backend.is_bayesian

        # Get requested draws for HDI plotting (Bayesian only).
        if is_bayesian:
            idata = self._model_backend.require_idata()
            mu = idata[group].dataset["mu"]
            if interval_type == "predictive":
                predictive_group = f"{group}_predictive"
                predictive = (
                    idata[predictive_group].dataset
                    if predictive_group in idata.children
                    else None
                )
                if predictive is None or "y_hat" not in predictive:
                    raise ValueError(
                        f"interval_type='predictive' requires {group} predictive "
                        f"samples ('y_hat') in idata.{predictive_group}"
                    )
                interval_source = predictive["y_hat"]
            else:
                interval_source = mu

        if units is None and n_sample <= 0:
            raise ValueError("n_sample must be positive when units is not provided")

        # Select units to plot
        all_units = self.data[self.unit_fe_variable].unique()

        selected_units: np.ndarray | list[str]
        if units is not None:
            selected_units = units
        elif self.n_units <= n_sample:
            selected_units = all_units
        else:
            if select == "random":
                rng = np.random.default_rng(42)
                selected_units = rng.choice(all_units, size=n_sample, replace=False)
            elif select == "extreme":
                # Select units with the largest and smallest mean outcomes
                unit_means = self.data.groupby(self.unit_fe_variable, observed=True)[
                    self.outcome_variable_name
                ].mean()
                n_each = max(1, n_sample // 2)
                top = unit_means.nlargest(n_each).index.tolist()
                bottom = unit_means.nsmallest(n_sample - n_each).index.tolist()
                selected_units = top + bottom
            elif select == "high_variance":
                # Select units with the most within-unit variation
                unit_var = self.data.groupby(self.unit_fe_variable, observed=True)[
                    self.outcome_variable_name
                ].var()
                selected_units = unit_var.nlargest(n_sample).index.tolist()

        if len(selected_units) == 0:
            raise ValueError("plot_trajectories() requires at least one unit")

        # Create only the subplots we need
        n_units_plot = len(selected_units)
        ncols = min(3, n_units_plot)
        nrows = (n_units_plot + ncols - 1) // ncols

        fig = plt.figure(figsize=(5 * ncols, 3 * nrows))
        gs = GridSpec(nrows, ncols, figure=fig)
        axes = [
            fig.add_subplot(gs[idx // ncols, idx % ncols])
            for idx in range(n_units_plot)
        ]

        # Plot each unit
        for idx, unit in enumerate(selected_units):
            ax = axes[idx]

            # Get indices for this unit in original data order
            unit_mask = self.data[self.unit_fe_variable] == unit
            unit_obs_indices = np.where(unit_mask)[0]

            # Get time values and compute sort order
            time_vals = self.data.loc[unit_mask, self.time_fe_variable].values
            sort_order = np.argsort(time_vals)
            sorted_time_vals = time_vals[sort_order]
            sorted_obs_indices = unit_obs_indices[sort_order]

            # Get actual y values (sorted by time)
            y_actual = self.design["y"].values.flatten()[sorted_obs_indices]

            # Plot actual
            ax.plot(
                sorted_time_vals,
                y_actual,
                "o-",
                label="Actual",
                alpha=0.7,
            )

            if is_bayesian:
                # Get the requested mu draws for this unit's sorted observations.
                # Squeeze out treated_units dimension
                unit_mu = mu.isel(obs_ind=sorted_obs_indices.tolist())
                if "treated_units" in unit_mu.dims:
                    unit_mu = unit_mu.squeeze("treated_units", drop=True)
                unit_interval = interval_source.isel(
                    obs_ind=sorted_obs_indices.tolist()
                )
                if "treated_units" in unit_interval.dims:
                    unit_interval = unit_interval.squeeze("treated_units", drop=True)

                # Plot fitted mean
                ax.plot(
                    sorted_time_vals,
                    unit_mu.mean(dim=["chain", "draw"]).values,
                    "s--",
                    color="C1",
                    label="Prior expected" if group == "prior" else "Fitted",
                    alpha=0.7,
                )

                _plot_interval_band(
                    sorted_time_vals,
                    unit_interval,
                    ax,
                    ci_prob=hdi_prob,
                    ci_kind="hdi",
                    plot_hdi_kwargs={
                        "color": "C1",
                        "fill_kwargs": {
                            "alpha": 0.2,
                            "label": f"{hdi_prob * 100:g}% HDI ({group} "
                            f"{'predictive outcome' if interval_type == 'predictive' else 'expected outcome'})",
                        },
                    },
                )
            else:
                # OLS: get fitted values for this unit
                y_fitted = np.squeeze(self.model.predict(self.design["X"]))[
                    sorted_obs_indices
                ]
                ax.plot(
                    sorted_time_vals,
                    y_fitted,
                    "s--",
                    label="Fitted",
                    alpha=0.7,
                )

            ax.set_title(f"Unit: {unit}", fontsize=10)
            ax.set_xlabel(self.time_fe_variable)
            ax.set_ylabel(
                f"{self.outcome_variable_name} (within-transformed)"
                if self.fe_method == "demeaned"
                else self.outcome_variable_name
            )
            if idx == 0:
                ax.legend(fontsize=8)

        plt.tight_layout()
        return fig, np.array(axes)

    def plot_residuals(
        self,
        kind: Literal["scatter", "histogram", "qq"] = "scatter",
    ) -> tuple[plt.Figure, plt.Axes]:
        """Plot residual diagnostics.

        Parameters
        ----------
        kind : {"scatter", "histogram", "qq"}, default="scatter"
            Type of residual plot:

            - "scatter": Residuals vs fitted values
            - "histogram": Distribution of residuals
            - "qq": Q-Q plot for normality check

        Returns
        -------
        tuple of :class:`~matplotlib.figure.Figure` and :class:`~matplotlib.axes.Axes`
            Figure and axes objects
        """
        plot_data = self.get_plot_data()

        # Calculate residuals
        residuals = plot_data["y_actual"] - plot_data["y_fitted"]

        fig, ax = plt.subplots(figsize=(10, 6))

        if kind == "scatter":
            ax.scatter(plot_data["y_fitted"], residuals, alpha=0.5)
            ax.axhline(y=0, color="r", linestyle="--")
            ax.set_xlabel("Fitted Values")
            ax.set_ylabel("Residuals")
            ax.set_title("Residuals vs Fitted Values")

        elif kind == "histogram":
            ax.hist(residuals, bins=50, edgecolor="black")
            ax.set_xlabel("Residuals")
            ax.set_ylabel("Count")
            ax.set_title("Distribution of Residuals")

        elif kind == "qq":
            stats.probplot(residuals, dist="norm", plot=ax)
            # Update colors to match the rest of the plots
            ax.get_lines()[0].set_markerfacecolor("C0")
            ax.get_lines()[0].set_markeredgecolor("C0")
            ax.get_lines()[1].set_color("C1")
            ax.set_title("Q-Q Plot")

        plt.tight_layout()
        return fig, ax
