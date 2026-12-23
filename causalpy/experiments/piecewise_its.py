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
"""Piecewise Interrupted Time Series Analysis (Segmented Regression)."""

import ast
import re
from typing import Any, Literal

import numpy as np
import pandas as pd
import xarray as xr
from matplotlib import pyplot as plt
from patsy import ModelDesc
from sklearn.base import RegressorMixin

from causalpy._arviz_compat import hdi_bound_arrays
from causalpy.constants import HDI_PROB, LEGEND_FONT_SIZE
from causalpy.custom_exceptions import FormulaException
from causalpy.experiments._response_type import (
    check_response_type,
    finish_response_plot,
    response_metadata,
)
from causalpy.experiments._results import CausalResult
from causalpy.experiments.model_adapter import build_coords
from causalpy.formula_utils import build_formula_matrices
from causalpy.input_data import DataFrameLike, to_pandas
from causalpy.plot_utils import (
    _PosteriorPlotStyle,
    format_r2_score,
    has_posterior_draws,
    plot_posterior_over_x,
)
from causalpy.pymc_models import LinearRegression, PyMCModel
from causalpy.reporting import EffectSummary
from causalpy.transforms import (  # noqa: F401
    _threshold_in_column_timezone,
    ramp,
    step,
)

from .base import BaseExperiment


class PiecewiseITS(BaseExperiment[CausalResult]):
    """
    Piecewise Interrupted Time Series (Segmented Regression) experiment.

    This class implements segmented-regression / piecewise linear models for
    Interrupted Time Series analysis with **known** interruption dates. Unlike
    the standard :class:`InterruptedTimeSeries` which fits a model to pre-intervention
    data and forecasts a counterfactual, `PiecewiseITS` fits **one model to the
    full time series** and estimates explicit level and/or slope changes at each
    interruption.

    The model uses patsy formulas with custom `step()` and `ramp()` transforms:

    - ``step(time, threshold)``: Creates a binary indicator (1 if time >= threshold)
      for level changes
    - ``ramp(time, threshold)``: Creates a ramp function (max(0, time - threshold))
      for slope changes

    Parameters
    ----------
    data : dataframe-like
        Time series data as any eager dataframe Narwhals supports, such as
        pandas, Polars, or PyArrow. The time axis comes from the ``step()`` or
        ``ramp()`` column in the formula, not from the index, so a dataframe
        without an index works here. Converted to pandas internally.
    formula : str
        A patsy formula specifying the model. Must include at least one
        ``step()`` or ``ramp()`` term, and all such terms must use the same
        time variable. Example:
        ``"y ~ 1 + t + step(t, 50) + ramp(t, 50)"``
    model : PyMCModel or RegressorMixin, optional
        A PyMC (Bayesian) or sklearn (OLS) model. If None, defaults to a PyMC
        LinearRegression model.

    Attributes
    ----------
    formula : str
        The patsy formula used for the model.
    interruption_times : list
        Canonicalized interruption thresholds extracted from the formula.
    labels : list[str]
        Names of all coefficients in the design matrix.

    Notes
    -----
    **Lazy lifecycle**

    Construction only validates input and builds the design matrix — nothing
    is sampled. Call :meth:`fit` to run posterior inference (it returns
    ``self``, so construction and fitting chain in one expression), and
    optionally :meth:`sample_prior_predictive` first for prior predictive
    checks (``plot(group="prior")``, ``effect_summary(group="prior")``).
    Results live on ``exp.result`` / ``exp.prior_result``.

    **Estimate extraction**

    One model is fitted to the full time series. The no-intervention counterfactual is predicted after setting every ``step()`` and ``ramp()`` design-matrix column to zero, and the pointwise effect is the fitted conditional expectation minus that counterfactual expectation. Bayesian backends contrast posterior ``mu`` values, OLS contrasts point predictions, and the cumulative effect is the running sum.

    The `step` and `ramp` transforms are patsy stateful transforms that handle
    both numeric and datetime time columns. For datetime, thresholds can be
    specified as strings (e.g., '2020-06-01') or :class:`pandas.Timestamp` objects.

    Bare datetime predictors are represented as continuous elapsed days. Use
    ``C(date)`` when date fixed effects are intended instead.

    References
    ----------
    - Wagner AK, et al. (2002). Segmented regression analysis of interrupted
      time series studies in medication use research. Journal of Clinical
      Pharmacy and Therapeutics.
    - Lopez Bernal J, et al. (2017). Interrupted time series regression for
      the evaluation of public health interventions: a tutorial. Int J Epidemiol.

    Examples
    --------
    >>> import causalpy as cp
    >>> import pandas as pd
    >>> import numpy as np
    >>> # Generate simple piecewise data
    >>> np.random.seed(42)
    >>> t = np.arange(100)
    >>> y = (
    ...     10
    ...     + 0.1 * t
    ...     + 5 * (t >= 50)
    ...     + 0.2 * np.maximum(0, t - 50)
    ...     + np.random.normal(0, 1, 100)
    ... )
    >>> df = pd.DataFrame({"t": t, "y": y})
    >>> result = cp.PiecewiseITS(
    ...     df,
    ...     formula="y ~ 1 + t + step(t, 50) + ramp(t, 50)",
    ...     model=cp.pymc_models.LinearRegression(
    ...         sample_kwargs={"random_seed": 42, "progressbar": False}
    ...     ),
    ... ).fit()

    **Different effects per intervention:**

    >>> # Level change only at t=50, level + slope change at t=100
    >>> result = cp.PiecewiseITS(
    ...     df,
    ...     formula="y ~ 1 + t + step(t, 50) + step(t, 100) + ramp(t, 100)",
    ...     model=...,
    ... )  # doctest: +SKIP

    **With datetime thresholds:**

    >>> df["date"] = pd.date_range("2020-01-01", periods=100, freq="D")
    >>> result = cp.PiecewiseITS(
    ...     df,
    ...     formula="y ~ 1 + date + step(date, '2020-02-20') + ramp(date, '2020-02-20')",
    ...     model=...,
    ... )  # doctest: +SKIP
    """

    supports_ols = True
    supports_bayes = True
    _default_model_class = LinearRegression

    def __init__(
        self,
        data: DataFrameLike,
        formula: str,
        model: PyMCModel | RegressorMixin | None = None,
    ) -> None:
        super().__init__(model=model)

        # Store configuration
        self.expt_type = "Piecewise Interrupted Time Series"
        self.formula = formula
        self.data = to_pandas(data)

        # Rename the index to "obs_ind" for consistency
        self.data.index.name = "obs_ind"

        # Parse and validate step/ramp terms before any downstream logic.
        self._step_ramp_terms = self._parse_step_ramp_terms()
        self._validate_inputs()
        self.time_col = self._extract_time_column(self._step_ramp_terms)
        self.interruption_times = self._extract_and_canonicalize_interruption_times(
            self._step_ramp_terms, self.time_col
        )

        # Parse formula with datetime-aware Patsy handling.
        y, X = build_formula_matrices(formula, self.data)
        self.outcome_variable_name = y.design_info.column_names[0]
        self._y_design_info = y.design_info
        self._x_design_info = X.design_info
        self.labels = list(X.design_info.column_names)

        # Convert to numpy arrays
        y_array = np.asarray(y)
        X_array = np.asarray(X)

        n_obs = X_array.shape[0]

        # Bundle into xr.Dataset
        self.design = self._build_design_dataset(
            X_array,
            y_array,
            obs_ind=np.arange(n_obs),
            coeffs=self.labels,
        )

        # Track which columns are interruption-related (for counterfactual)
        self._interruption_cols = self._get_interruption_column_indices()

        # Derive the post-intervention window deterministically from config
        self._create_post_intervention_attributes()

    def _validate_inputs(self) -> None:
        """Validate input data and formula."""
        # Check formula contains at least one step() or ramp() term
        if not self._step_ramp_terms:
            raise FormulaException(
                "Formula must contain at least one step() or ramp() term. "
                "Example: 'y ~ 1 + t + step(t, 50) + ramp(t, 50)'"
            )

    @staticmethod
    def _parse_step_ramp_factor(factor_name: str) -> list[dict[str, str]]:
        """Extract bare ``step`` and ``ramp`` calls from one Patsy factor."""
        expression = ast.parse(factor_name, mode="eval")
        calls = []
        for node in ast.walk(expression):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in {"step", "ramp"}
                and len(node.args) == 2
                and isinstance(node.args[0], ast.Name)
            ):
                threshold = ast.get_source_segment(factor_name, node.args[1])
                calls.append(
                    {
                        "transform": node.func.id,
                        "variable": node.args[0].id,
                        "raw_threshold": threshold or ast.unparse(node.args[1]),
                    }
                )
        return calls

    def _parse_step_ramp_terms(self) -> list[dict[str, str]]:
        """Parse step/ramp terms into structured metadata."""
        return [
            call
            for term in ModelDesc.from_formula(self.formula).rhs_termlist
            for factor in term.factors
            for call in self._parse_step_ramp_factor(factor.name())
        ]

    def _extract_time_column(self, terms: list[dict[str, str]]) -> str:
        """Extract and validate the unique time column used by step/ramp calls."""
        variables = {term["variable"] for term in terms}
        if len(variables) != 1:
            raise FormulaException(
                "All step()/ramp() terms must use exactly one time variable in this "
                "version of PiecewiseITS. Mixed variables are not yet supported."
            )
        time_col = next(iter(variables))
        if time_col not in self.data.columns:
            raise FormulaException(
                f"Time variable '{time_col}' from step()/ramp() terms is not present "
                "in the input data."
            )
        return time_col

    def _extract_and_canonicalize_interruption_times(
        self, terms: list[dict[str, str]], time_col: str
    ) -> list[int | float | pd.Timestamp]:
        """Extract thresholds and canonicalize them to numeric or Timestamp."""
        time_values = self.data[time_col]
        is_datetime = pd.api.types.is_datetime64_any_dtype(time_values)
        is_numeric = pd.api.types.is_numeric_dtype(time_values)

        if not is_datetime and not is_numeric:
            raise FormulaException(
                f"Time variable '{time_col}' must be numeric or datetime-like to be "
                "used with step()/ramp()."
            )

        canonical_thresholds: list[int | float | pd.Timestamp] = []
        for term in terms:
            raw_threshold = term["raw_threshold"].strip()
            if (
                len(raw_threshold) >= 2
                and raw_threshold[0] in "'\""
                and raw_threshold[-1] == raw_threshold[0]
            ):
                raw_threshold = raw_threshold[1:-1]

            if is_datetime:
                try:
                    parsed = pd.to_datetime(raw_threshold, errors="raise")
                except (TypeError, ValueError) as exc:
                    raise FormulaException(
                        f"Invalid datetime threshold '{term['raw_threshold']}' for "
                        f"time variable '{time_col}'."
                    ) from exc
                value = _threshold_in_column_timezone(
                    parsed, self._time_column_timezone_origin(time_values, time_col)
                )
            else:
                try:
                    if re.fullmatch(r"[-+]?\d+", raw_threshold):
                        value = int(raw_threshold)
                    else:
                        value = float(raw_threshold)
                except ValueError as exc:
                    raise FormulaException(
                        f"Invalid numeric threshold '{term['raw_threshold']}' for "
                        f"time variable '{time_col}'."
                    ) from exc

            if value not in canonical_thresholds:
                canonical_thresholds.append(value)

        return canonical_thresholds

    def _get_interruption_column_indices(self) -> list[int]:
        """Get indices of columns related to interruptions (step/ramp terms)."""
        indices: list[int] = []
        for term in self._x_design_info.terms:
            if any(
                self._parse_step_ramp_factor(factor.name()) for factor in term.factors
            ):
                term_slice = self._x_design_info.term_slices[term]
                indices.extend(range(term_slice.start, term_slice.stop))
        return indices

    def _fit_inputs(self) -> tuple[xr.DataArray, xr.DataArray, dict[str, Any]]:
        """Return the full-window design matrices and coordinates for build."""
        X = self.design["X"]
        return (
            X,
            self.design["y"],
            build_coords(self.labels, X.shape[0]),
        )

    def _finalize(self, group: Literal["prior", "posterior"]) -> None:
        """Compute the group's result bundle from its draws and assign it.

        The body is the historical inline fit-and-contrast block with the
        draw group threaded through prediction and scoring. Posterior fits
        score against the observed full series; prior draws are not scored
        (R² against observed data is not informative under a prior).

        Bundle mapping: ``predictions_pre`` carries the fitted expectation
        over the FULL window and ``impact_pre`` the full pointwise effect;
        ``predictions_post`` / ``impact_post`` are the counterfactual /
        effect slices over the post-intervention window (at or after the
        earliest interruption, not the first formula term), reindexed onto
        ``datapost``.
        """
        X = self.design["X"]
        y = self.design["y"]

        # Fitted expectation over the full window
        predictions = self._model_backend.predict(X=X, group=group)

        # Counterfactual: predict with every step/ramp column zeroed
        X_cf = X.copy()
        for idx in self._interruption_cols:
            X_cf[:, idx] = 0
        y_counterfactual = self._model_backend.predict(X=X_cf, group=group)

        effect = predictions.isel(treated_units=0) - y_counterfactual.isel(
            treated_units=0
        )

        score = None
        if group == "posterior":
            score = self._model_backend.score(X=X, y=y)

        # Post-intervention window slices (deterministic window from config)
        post_indices = np.where(
            np.asarray(self.data[self.time_col] >= self._earliest_interruption_time())
        )[0]
        predictions_post = (
            y_counterfactual.isel(obs_ind=post_indices)
            .assign_coords(obs_ind=self.datapost.index)
            .transpose(..., "obs_ind", "treated_units")
        )
        impact_post = effect.isel(obs_ind=post_indices).assign_coords(
            obs_ind=self.datapost.index
        )

        bundle = CausalResult(
            predictions_pre=predictions,
            predictions_post=predictions_post,
            impact_pre=effect,
            impact_post=impact_post,
            impact_post_cumulative=impact_post.cumsum(dim="obs_ind"),
            score=score,
        )
        self._assign_bundle(group, bundle)

    def _time_column_timezone_origin(
        self, time_values: pd.Series, time_col: str
    ) -> pd.Timestamp:
        """First non-null time, the origin used to place a threshold in that zone."""
        present = time_values.dropna()
        if present.empty:
            raise FormulaException(
                f"Time variable '{time_col}' has no non-null values, so a datetime "
                "threshold cannot be placed in the column's timezone."
            )
        return pd.Timestamp(present.iloc[0])

    def _index_post_window_on_time_column(self) -> None:
        """Window the post period on the formula time column, not the row index.

        ``datapost`` is masked by that column but otherwise keeps the caller's
        index. A RangeIndex from pandas, or the one ``to_pandas`` assigns to
        Polars and PyArrow, is then one step off the model's clock, and a date
        window cannot be compared with it. Unique times become the post index
        that ``effect_summary`` and the post ``obs_ind`` coordinates already
        read. An index that already equals the time column is left alone.
        """
        time_values = self.data[self.time_col]
        # Nulls are not times: ``duplicated`` would treat a repeated NaN/NaT/NA
        # as a duplicate, but a missing clock never becomes a post-window label.
        if time_values.dropna().duplicated().any():
            raise FormulaException(
                f"Time variable '{self.time_col}' has duplicate observed times. "
                "PiecewiseITS windows effects on that column, so each observed "
                "time must be unique."
            )
        if self.datapost.empty:
            return
        time_index = pd.Index(self.datapost[self.time_col])
        if self.datapost.index.equals(time_index):
            return
        self.datapost.index = time_index
        self.datapost.index.name = "obs_ind"

    def _earliest_interruption_time(self) -> int | float | pd.Timestamp:
        """Return the earliest interruption, independent of formula order."""
        return min(self.interruption_times)

    def _create_post_intervention_attributes(self) -> None:
        """Derive the post-intervention window from configuration.

        The "post-intervention" portion is defined as all observations at or
        after the earliest interruption time, not the first ``step()`` or
        ``ramp()`` term in the formula. Deterministic: no draws involved.
        """
        if not self.interruption_times:
            # No interruptions - all data is "pre-intervention"
            self.datapost = self.data.iloc[0:0]  # Empty DataFrame
            self.datapost.index.name = "obs_ind"
            return

        earliest_interruption = self._earliest_interruption_time()

        # Post-intervention = time >= earliest interruption (inclusive)
        post_mask = self.data[self.time_col] >= earliest_interruption

        # Create datapost - the post-intervention data
        self.datapost = self.data[post_mask].copy()
        self.datapost.index.name = "obs_ind"
        self._index_post_window_on_time_column()

    def summary(self, round_to: int | None = None) -> None:
        """Print summary of main results and model coefficients.

        Parameters
        ----------
        round_to : int, optional
            Number of decimals used to round results. Defaults to 2.
        """
        print(f"{self.expt_type:=^80}")
        print(f"Formula: {self.formula}")
        print(f"Interruption times: {self.interruption_times}")
        self.print_coefficients(round_to)

    def _response_predictions(
        self,
        bundle: CausalResult,
        *,
        response_type: str,
        group: Literal["prior", "posterior"],
    ) -> tuple[xr.DataArray, xr.DataArray]:
        """Return fitted and full-window counterfactual outcomes.

        Expected counterfactuals follow the stored structural contrast.
        Predictive counterfactuals must be sampled on the zeroed design:
        subtracting an expected effect from a noisy factual outcome does
        not give the counterfactual outcome distribution for general models.
        """
        if check_response_type(response_type) == "expectation":
            fitted = bundle.predictions_pre.isel(treated_units=0)
            return fitted, fitted - bundle.impact_pre
        X = self.design["X"]
        fitted = self._model_backend.predict_response(
            X=X, quantity="y_hat", group=group
        ).isel(treated_units=0)
        X_cf = X.copy()
        X_cf[:, self._interruption_cols] = 0
        counterfactual = self._model_backend.predict_response(
            X=X_cf, quantity="y_hat", group=group
        ).isel(treated_units=0)
        return fitted, counterfactual

    def plot(
        self,
        *,
        group: Literal["prior", "posterior"] = "posterior",
        round_to: int | None = 2,
        ci_prob: float = HDI_PROB,
        kind: Literal["ribbon", "histogram", "spaghetti"] = "ribbon",
        ci_kind: Literal["hdi", "eti"] = "hdi",
        num_samples: int = 50,
        response_type: Literal["expectation", "prediction"] = "expectation",
        show_response_annotation: bool | None = None,
        figsize: tuple[float, float] = (10, 10),
        show: bool = True,
        legend_kwargs: dict[str, Any] | None = None,
    ) -> tuple[plt.Figure, list[plt.Axes]]:
        """Plot the piecewise interrupted time-series results.

        Parameters
        ----------
        group : {"prior", "posterior"}, default "posterior"
            Which draw group to plot. ``"prior"`` renders the reduced
            prior-check panel set — the prior-implied fitted and
            counterfactual series against the observations only — and
            requires :meth:`sample_prior_predictive`; ``"posterior"``
            (default) renders the full three-panel layout and requires
            :meth:`fit`. The two groups intentionally return different axes
            layouts.
            Uncertainty styling and ``figsize`` apply to both groups; ``round_to`` only affects posterior annotations.
        round_to : int, optional
            Number of decimals used to round numerical results in the figure
            title. Defaults to 2. Use ``None`` to render raw numbers.
        ci_prob : float
            Probability mass of the highest density interval drawn around the
            fitted, counterfactual, causal effect, and cumulative effect
            bands. Must be in ``(0, 1]``. Ignored for OLS models. Defaults
            to :data:`~causalpy.constants.HDI_PROB` (currently 0.94).
        kind : {"ribbon", "histogram", "spaghetti"}, optional
            How posterior uncertainty is rendered via
            :func:`~causalpy.plot_utils.plot_posterior_over_x`. Defaults to ``"ribbon"``.
            For ``"spaghetti"``, legends use draw lines rather than a shaded
            band. For ``"histogram"``, uncertainty is shown as a 2D density
            heatmap with a mean line overlay (no ribbon patch for legends).
        ci_kind : {"hdi", "eti"}, optional
            Credible interval type when ``kind="ribbon"``. Defaults to
            ``"hdi"``.
        num_samples : int, optional
            Number of posterior draws when ``kind="spaghetti"``. Defaults
            to 50. Ignored for other kinds.
        response_type : {"expectation", "prediction"}, default "expectation"
            Which quantity the outcome bands represent. Structural-effect
            and cumulative-effect panels retain their expectation contrast.
            ``"expectation"`` uses the conditional mean ``mu`` and excludes
            observation noise. ``"prediction"`` uses predictive
            ``y_hat`` and includes observation noise. Stored results stay on
            ``mu``. Point-estimate backends reject ``"prediction"``.
        show_response_annotation : bool, optional
            Whether to add a small figure note naming the quantity and, for
            ribbon plots, the interval. ``None`` (default) annotates Bayesian
            ribbon plots and leaves histogram, spaghetti, and point-estimate
            figures unlabeled. ``True`` always annotates; ``False`` never does.

        figsize : tuple of (float, float)
            Width and height of the figure in inches, passed to
            :func:`matplotlib.pyplot.subplots`. Defaults to ``(10, 10)``.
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
            The three axes (top: observed, fitted and counterfactual;
            middle: causal effect; bottom: cumulative effect).
        """
        return self._render_plot(
            show=show,
            legend_kwargs=legend_kwargs,
            group=group,
            round_to=round_to,
            ci_prob=ci_prob,
            kind=kind,
            ci_kind=ci_kind,
            num_samples=num_samples,
            response_type=response_type,
            show_response_annotation=show_response_annotation,
            figsize=figsize,
        )

    def _plot(
        self,
        *,
        group: Literal["prior", "posterior"] = "posterior",
        round_to: int | None = 2,
        ci_prob: float = HDI_PROB,
        kind: Literal["ribbon", "histogram", "spaghetti"] = "ribbon",
        ci_kind: Literal["hdi", "eti"] = "hdi",
        num_samples: int = 50,
        response_type: Literal["expectation", "prediction"] = "expectation",
        show_response_annotation: bool | None = None,
        figsize: tuple[float, float] = (10, 10),
        **kwargs: Any,
    ) -> tuple[plt.Figure, list[plt.Axes]]:
        """
        Plot the posterior or prior-check figure.

        Consumes the resolved group bundle injected by
        :meth:`~causalpy.experiments.base.BaseExperiment._render_plot`.
        Uncertainty bands are drawn only when the container carries draws;
        point-estimate backends (singleton ``chain``/``draw``) get bare
        lines.

        Parameters
        ----------
        group : {"prior", "posterior"}
            ``"prior"`` renders the reduced single-panel prior-check figure
            via :meth:`_plot_prior_checks`; ``"posterior"`` renders the full
            three-panel layout.
        round_to : int, optional
            Number of decimals for rounding. Defaults to 2.
        ci_prob : float, optional
            Probability mass of the credible interval drawn around the
            fitted, counterfactual, causal effect, and cumulative effect bands.
            Must be in ``(0, 1]``. Defaults to
            :data:`~causalpy.constants.HDI_PROB` (currently 0.94).
        figsize : tuple of (float, float), optional
            Width and height of the figure in inches. Defaults to ``(10, 10)``.

        Returns
        -------
        fig : :class:`~matplotlib.figure.Figure`
            The matplotlib figure.
        ax : list of :class:`~matplotlib.axes.Axes`
            List of axes objects.
        """
        bundle = self._require_bundle(group)
        y_pred_mu, y_cf_mu = self._response_predictions(
            bundle,
            response_type=response_type,
            group=group,
        )
        style: _PosteriorPlotStyle = {
            "ci_prob": ci_prob,
            "kind": kind,
            "ci_kind": ci_kind,
            "num_samples": num_samples,
        }
        if group == "prior":
            fig, ax = self._plot_prior_checks(
                predictions=y_pred_mu,
                counterfactual=y_cf_mu,
                style=style,
                figsize=figsize,
            )
            return finish_response_plot(
                fig,
                ax,
                group=group,
                response_type=response_type,
                ci_prob=ci_prob,
                ci_kind=ci_kind,
                kind=kind,
                show_response_annotation=show_response_annotation,
                has_draws=has_posterior_draws(y_pred_mu),
            )

        with_uncertainty = has_posterior_draws(y_pred_mu)
        time_values = self.data[self.time_col].values
        effect = bundle.impact_pre
        cumulative_effect = bundle.impact_pre.cumsum(dim="obs_ind")

        fig, ax = plt.subplots(3, 1, sharex=True, figsize=figsize, layout="tight")

        # TOP PLOT: Observed, Fitted, and Counterfactual
        (h_obs,) = ax[0].plot(
            time_values,
            self.design["y"].isel(treated_units=0),
            "k.",
            label="Observations",
        )
        if with_uncertainty:
            # Fitted values (mu)
            h_line_fit, h_patch_fit = plot_posterior_over_x(
                time_values,
                y_pred_mu,
                ax=ax[0],
                **style,
                plot_hdi_kwargs={"color": "C0"},
            )
            # Counterfactual
            h_line_cf, h_patch_cf = plot_posterior_over_x(
                time_values,
                y_cf_mu,
                ax=ax[0],
                **style,
                plot_hdi_kwargs={"color": "C1"},
            )
            handles: list[Any] = [
                h_obs,
                tuple(h_line_fit)
                if isinstance(h_line_fit, list)
                else (h_line_fit, h_patch_fit),
                tuple(h_line_cf)
                if isinstance(h_line_cf, list)
                else (h_line_cf, h_patch_cf),
            ]
            labels_legend = ["Observations", "Fitted", "Counterfactual"]
        else:
            ax[0].plot(
                time_values,
                y_pred_mu.mean(dim=["chain", "draw"]),
                "C0-",
                label="Fitted",
                linewidth=2,
            )
            ax[0].plot(
                time_values,
                y_cf_mu.mean(dim=["chain", "draw"]),
                "C1--",
                label="Counterfactual",
                linewidth=2,
            )

        ax[0].set(
            title=f"Piecewise ITS: {format_r2_score(bundle.score, round_to=round_to)}",
            ylabel=self.outcome_variable_name,
        )

        # MIDDLE PLOT: Causal Effect
        if with_uncertainty:
            plot_posterior_over_x(
                time_values,
                effect,
                ax=ax[1],
                **style,
                plot_hdi_kwargs={"color": "C2"},
            )
            ax[1].axhline(y=0, c="k", linestyle="--", alpha=0.5)
            ax[1].fill_between(
                time_values,
                y1=effect.mean(dim=["chain", "draw"]).values,
                alpha=0.25,
                color="C2",
            )
        else:
            effect_mean = effect.mean(dim=["chain", "draw"])
            ax[1].plot(time_values, effect_mean, "C2-", linewidth=2)
            ax[1].fill_between(time_values, y1=effect_mean, alpha=0.25, color="C2")
            ax[1].axhline(y=0, c="k", linestyle="--", alpha=0.5)
        ax[1].set(title="Expected outcome contrast", ylabel="Effect")

        # BOTTOM PLOT: Cumulative Effect
        if with_uncertainty:
            plot_posterior_over_x(
                time_values,
                cumulative_effect,
                ax=ax[2],
                **style,
                plot_hdi_kwargs={"color": "C3"},
            )
        else:
            ax[2].plot(
                time_values,
                cumulative_effect.mean(dim=["chain", "draw"]),
                "C3-",
                linewidth=2,
            )
        ax[2].axhline(y=0, c="k", linestyle="--", alpha=0.5)
        ax[2].set(
            title="Cumulative expected outcome contrast", ylabel="Cumulative effect"
        )

        # Add vertical lines for interruptions
        for i, t_k in enumerate(self.interruption_times):
            for a in ax:
                a.axvline(
                    x=t_k,
                    ls="-",
                    lw=2,
                    color="red",
                    alpha=0.7,
                    label=f"Interruption {i}" if a == ax[0] else None,
                )
            if with_uncertainty:
                handles.append(plt.Line2D([0], [0], color="red", lw=2))
                labels_legend.append(f"Interruption {i}")

        if with_uncertainty:
            ax[0].legend(
                handles=handles, labels=labels_legend, fontsize=LEGEND_FONT_SIZE
            )
        else:
            # Collect labelled artists (including the interruption lines)
            ax[0].legend(fontsize=LEGEND_FONT_SIZE)

        return finish_response_plot(
            fig,
            ax,
            group=group,
            response_type=response_type,
            ci_prob=ci_prob,
            ci_kind=ci_kind,
            kind=kind,
            show_response_annotation=show_response_annotation,
            has_draws=has_posterior_draws(y_pred_mu),
        )

    def _plot_prior_checks(
        self,
        *,
        predictions: xr.DataArray,
        counterfactual: xr.DataArray,
        style: _PosteriorPlotStyle,
        figsize: tuple[float, float],
    ) -> tuple[plt.Figure, list[plt.Axes]]:
        """Render the reduced prior-check panel set.

        Prior-implied bands are typically far wider than the data, so the
        effect panels are dropped rather than autoscaled into uselessness.
        The question a prior check answers is whether the prior-implied
        fitted and counterfactual series are plausible against the observed
        series — one panel suffices.
        """
        y_pred_mu, y_cf_mu = predictions, counterfactual
        time_values = self.data[self.time_col].values

        fig, ax = plt.subplots(1, 1, figsize=figsize, layout="tight")
        (h_obs,) = ax.plot(
            time_values,
            self.design["y"].isel(treated_units=0),
            "k.",
            label="Observations",
        )
        h_line_fit, h_patch_fit = plot_posterior_over_x(
            time_values,
            y_pred_mu,
            ax=ax,
            **style,
            plot_hdi_kwargs={"color": "C0"},
        )
        h_line_cf, h_patch_cf = plot_posterior_over_x(
            time_values,
            y_cf_mu,
            ax=ax,
            **style,
            plot_hdi_kwargs={"color": "C1"},
        )
        for t_k in self.interruption_times:
            ax.axvline(x=t_k, ls="-", lw=2, color="red", alpha=0.7)
        ax.legend(
            handles=[
                h_obs,
                tuple(h_line_fit)
                if isinstance(h_line_fit, list)
                else (h_line_fit, h_patch_fit),
                tuple(h_line_cf)
                if isinstance(h_line_cf, list)
                else (h_line_cf, h_patch_cf),
            ],
            labels=["Observations", "Prior fitted", "Prior counterfactual"],
            fontsize=LEGEND_FONT_SIZE,
        )
        ax.set(title="Prior predictive check", ylabel=self.outcome_variable_name)

        return fig, [ax]

    def get_plot_data(
        self,
        *,
        group: Literal["prior", "posterior"] = "posterior",
        hdi_prob: float = HDI_PROB,
        response_type: Literal["expectation", "prediction"] = "expectation",
    ) -> pd.DataFrame:
        """
        Recover the data of the experiment along with prediction and effect information.

        HDI columns are included only when the prediction container carries
        posterior draws.

        Parameters
        ----------
        group : {"prior", "posterior"}, default "posterior"
            Which draw group to summarize. ``"prior"`` requires
            :meth:`sample_prior_predictive`; ``"posterior"`` requires
            :meth:`fit`.
        hdi_prob : float
            Probability for the highest density interval. Defaults to
            :data:`~causalpy.constants.HDI_PROB` (currently 0.94). Ignored
            when the prediction container has no posterior draws.
        response_type : {"expectation", "prediction"}, default "expectation"
            Which quantity the fitted/counterfactual columns use.
            ``"prediction"`` includes observation noise; effect columns
            retain their structural expectation contrast.
            Stored results stay on ``mu``.
            Point-estimate backends reject ``"prediction"``.

        Returns
        -------
        :class:`pandas.DataFrame`
            DataFrame containing observed data, predictions, and effects.
            The attributes record the fitted/counterfactual target, interval,
            and structural effect quantity.
            Not cached on the experiment.
        """
        bundle = self._require_bundle(group)
        y_pred_mu, y_cf_mu = self._response_predictions(
            bundle,
            response_type=response_type,
            group=group,
        )
        with_uncertainty = has_posterior_draws(y_pred_mu)
        hdi_pct = int(round(hdi_prob * 100))

        # Get time values
        time_values = self.data[self.time_col].values

        effect = bundle.impact_pre
        cumulative_effect = bundle.impact_pre.cumsum(dim="obs_ind")

        # Build DataFrame column-by-column so HDI columns interleave with the
        # quantities they describe.
        data: dict[str, Any] = {
            self.time_col: time_values,
            self.outcome_variable_name: self.design["y"].isel(treated_units=0).values,
            "fitted": y_pred_mu.mean(dim=["chain", "draw"]).values,
        }
        if with_uncertainty:
            fitted_lower, fitted_upper = hdi_bound_arrays(y_pred_mu, prob=hdi_prob)
            data[f"fitted_hdi_lower_{hdi_pct}"] = fitted_lower
            data[f"fitted_hdi_upper_{hdi_pct}"] = fitted_upper

        data["counterfactual"] = y_cf_mu.mean(dim=["chain", "draw"]).values
        if with_uncertainty:
            cf_lower, cf_upper = hdi_bound_arrays(y_cf_mu, prob=hdi_prob)
            data[f"counterfactual_hdi_lower_{hdi_pct}"] = cf_lower
            data[f"counterfactual_hdi_upper_{hdi_pct}"] = cf_upper

        data["effect"] = effect.mean(dim=["chain", "draw"]).values
        if with_uncertainty:
            effect_lower, effect_upper = hdi_bound_arrays(effect, prob=hdi_prob)
            data[f"effect_hdi_lower_{hdi_pct}"] = effect_lower
            data[f"effect_hdi_upper_{hdi_pct}"] = effect_upper

        data["cumulative_effect"] = cumulative_effect.mean(dim=["chain", "draw"]).values
        if with_uncertainty:
            cum_lower, cum_upper = hdi_bound_arrays(cumulative_effect, prob=hdi_prob)
            data[f"cumulative_effect_hdi_lower_{hdi_pct}"] = cum_lower
            data[f"cumulative_effect_hdi_upper_{hdi_pct}"] = cum_upper

        frame = pd.DataFrame(data)
        frame.attrs.update(
            response_metadata(
                response_type=response_type,
                group=group,
                quantity="predictive outcome"
                if response_type == "prediction"
                else "expected outcome",
                has_draws=with_uncertainty,
                ci_kind="hdi",
                ci_prob=hdi_prob,
            ),
            effect_quantity="expected structural contrast",
        )
        return frame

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
        """Generate a decision-ready summary of PiecewiseITS causal effects.

        Parameters
        ----------
        group : {"prior", "posterior"}, default "posterior"
            Which draw group to summarize. ``"prior"`` requires
            :meth:`sample_prior_predictive` and produces prior-appropriate
            prose — under a neutral prior, ``P(effect > 0)`` should sit near
            0.5, so a tail probability far from 0.5 flags a design-matrix or
            prior-specification problem rather than a causal finding.
            ``"posterior"`` requires :meth:`fit`.
        window : str, tuple, or slice, default "post"
            Time window on the formula time column in chronological order
            (see :meth:`BaseExperiment.effect_summary`).
        direction : {"increase", "decrease", "two-sided"}, default "increase"
            Direction for tail probability calculation (PyMC only).
        alpha : float, default 0.05
            Significance level for HDI/CI intervals (1-alpha confidence).
        cumulative : bool, default True
            Whether to include cumulative effect statistics.
        relative : bool, default True
            Whether to include relative effect statistics.
        min_effect : float, optional
            Region of Practical Equivalence (ROPE) threshold (PyMC only).
        treated_unit : str, optional
            Multi-unit experiments select which unit to analyse.
        period : None
            Not supported by PiecewiseITS; pass ``None``.
        prefix : str, default "Post-period"
            Prefix for prose generation.
        """
        from causalpy.reporting import (
            _effect_summary_timeseries,
            _extract_counterfactual,
            _extract_window,
        )

        if period is not None:
            raise ValueError(
                "period is not supported for PiecewiseITS. "
                "Use window to restrict the post-period summary."
            )

        # Resolve the group's bundle once; helpers consume containers.
        bundle = self._require_bundle(group)

        # Window on chronological labels and keep the impacts paired with them.
        # The counterfactual is selected by the same labels below.
        post_index = self.datapost.index
        post_impact = bundle.impact_post
        if not post_index.is_monotonic_increasing:
            post_index = post_index.sort_values()
            post_impact = post_impact.sel(obs_ind=post_index)

        windowed_impact, window_coords = _extract_window(
            post_impact,
            post_index,
            window,
            treated_unit=treated_unit,
        )
        counterfactual = _extract_counterfactual(
            bundle.predictions_post, window_coords, treated_unit=treated_unit
        )
        return _effect_summary_timeseries(
            windowed_impact,
            counterfactual,
            window_coords,
            direction=direction,
            alpha=alpha,
            cumulative=cumulative,
            relative=relative,
            min_effect=min_effect,
            prefix=prefix,
            experiment_type="piecewise_its",
            group=group,
        )
