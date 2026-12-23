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
"""Inverse propensity weighting."""

import warnings
from typing import Any, Literal, NoReturn

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.lines import Line2D
from patsy import PatsyError
from sklearn.linear_model import LinearRegression as sk_lin_reg

from causalpy.custom_exceptions import DataException
from causalpy.formula_utils import build_formula_matrices
from causalpy.input_data import DataFrameLike, to_pandas
from causalpy.pymc_models import PropensityScore

from ._results import ResultBundle
from .base import BaseExperiment


class InversePropensityWeighting(BaseExperiment[ResultBundle]):
    """A class to analyse inverse propensity weighting experiments.

    Parameters
    ----------
    data : dataframe-like
        Any eager dataframe Narwhals supports, such as pandas, Polars, or
        PyArrow. Converted to pandas internally.
    formula : str
        A Patsy formula for the propensity model, such as ``"trt ~ 1 + age + race"``. The left-hand side must be a single numeric 0/1 column or an unambiguous boolean column or expression such as ``I(trt == 1)``. Recode text and non-boolean categorical treatments as 0/1 or boolean. The right-hand side specifies the covariates used to estimate propensity scores.
    outcome_variable : str
        A string denoting the outcome variable in data to be reweighted.
    weighting_scheme : str
        A string denoting which weighting scheme to use among: 'raw',
        'robust', 'doubly_robust' or 'overlap'. See Aronow and Miller
        "Foundations of Agnostic Statistics" for discussion and computation
        of these weighting schemes.
    model : PropensityScore, optional
        A PyMC model that samples the posterior propensity scores. Defaults to PropensityScore. Sampler options are set through its ``sample_kwargs``, as in the example below.

    Notes
    -----
    **Lazy lifecycle**

    Construction validates the inputs and builds the design matrices — no
    sampling happens. Call :meth:`fit` to build the propensity graph and
    draw prior and posterior samples. The IPW diagnostics
    (:meth:`get_ate`, :meth:`plot_ate`, :meth:`plot_balance_ecdf`) are
    posterior-only and require :meth:`fit` first.

    **Estimate extraction**

    Fitting produces posterior propensity-score draws. ``get_ate()``
    post-processes one draw at a time: ``"raw"`` and ``"robust"`` contrast
    inverse-probability-weighted mean outcomes for the treated and control
    potential outcomes, ``"overlap"`` contrasts overlap-weighted means for
    the overlap population, and ``"doubly_robust"`` augments
    inverse-probability weighting with separate OLS outcome regressions
    before averaging over all observations. An unrecognized ``method`` raises
    ``ValueError`` instead of silently returning the doubly-robust contrast.

    Examples
    --------
    >>> import causalpy as cp
    >>> df = cp.load_data("nhefs")
    >>> seed = 42
    >>> result = cp.InversePropensityWeighting(
    ...     df,
    ...     formula="trt ~ 1 + age + race",
    ...     outcome_variable="outcome",
    ...     weighting_scheme="robust",
    ...     model=cp.pymc_models.PropensityScore(
    ...         sample_kwargs={
    ...             "draws": 100,
    ...             "target_accept": 0.95,
    ...             "random_seed": seed,
    ...             "progressbar": False,
    ...         },
    ...     ),
    ... ).fit()
    """

    supports_ols = False
    supports_bayes = True
    _default_model_class = PropensityScore
    model: PropensityScore

    #: No grouped result bundles: fitted state keys off the backend's
    #: posterior draws; read methods inspect ``.idata`` directly.
    _supports_results = False

    def __init__(
        self,
        data: DataFrameLike,
        formula: str,
        outcome_variable: str,
        weighting_scheme: str,
        model: PropensityScore | None = None,
    ) -> None:
        super().__init__(model=model)
        self.expt_type = "Inverse Propensity Score Weighting"
        self.data = to_pandas(data)
        self.data.index.name = "obs_ind"
        self.formula = formula
        self.outcome_variable = outcome_variable
        self.weighting_scheme = weighting_scheme
        self._build_design_matrices()
        self.input_validation()

    def _build_design_matrices(self) -> None:
        """Build design matrices for the propensity score model.

        Uses the patsy formula stored in ``self.formula`` to construct treatment
        and covariate matrices from ``self.data``. Patsy drops rows that are
        incomplete for that formula and keeps the rest in their original order.
        ``self.y`` is those same stored rows, taken by position. The caller's
        index is not used to align outcomes with propensities. Also creates an
        augmented design matrix (``self.X_outcome``) that includes the treatment
        indicator, for use with doubly-robust outcome modelling.
        """
        # Positional index: the dataframe return then reports kept row positions
        # in stored order. Aligning ``self.y`` by label would pair a propensity
        # with another unit's outcome.
        positional = self.data.set_axis(pd.RangeIndex(len(self.data)))
        try:
            t, X = build_formula_matrices(
                self.formula, positional, return_type="dataframe"
            )
        except PatsyError as err:
            raise DataException(
                f"Unable to evaluate propensity formula: {err}"
            ) from err
        self._t_design_info = t.design_info
        self._x_design_info = X.design_info
        self.labels = X.design_info.column_names
        self.t, self.X = self._treatment_column(t), np.asarray(X)
        kept_rows = np.asarray(X.index)
        self.y = np.asarray(self.data[self.outcome_variable])[kept_rows]

        COORDS = {"obs_ind": list(range(self.X.shape[0])), "coeffs": self.labels}
        self.coords = COORDS
        self.X_outcome = pd.DataFrame(self.X, columns=self.labels)
        self.X_outcome["trt"] = self.t
        self.coords["outcome_coeffs"] = self.X_outcome.columns

    @staticmethod
    def _treatment_column(t: pd.DataFrame) -> np.ndarray:
        """Return the formula's treatment as a single 0/1 column.

        Patsy codes a boolean treatment, such as a bool column or
        ``I(trt == 1)``, as one column per level, and its contrast matrix
        records how each level is coded. The treatment is the column coded 1
        for ``True`` and 0 for ``False``, whatever that column is named. A
        boolean treatment with no ``True`` level is all controls. A boolean
        treatment whose contrast has no such column is rejected, and so is any
        other treatment that spans several columns, such as a text or
        categorical column.
        """
        info = t.design_info
        names = info.column_names
        values = np.asarray(t)
        factors = list(info.factor_infos.values())
        levels = (
            factors[0].categories
            if len(info.terms) == 1
            and len(factors) == 1
            and factors[0].type == "categorical"
            else ()
        )
        if levels and all(isinstance(level, bool | np.bool_) for level in levels):
            if True not in levels:
                return np.zeros((len(values), 1))
            # Read the coding from the contrast matrix (rows are levels), not
            # from the column names: a custom contrast can name its columns freely.
            contrast = info.term_codings[info.terms[0]][0].contrast_matrices
            coding = np.asarray(contrast[factors[0].factor].matrix)
            is_treated = np.array([[bool(level)] for level in levels])
            treated_columns = np.flatnonzero((coding == is_treated).all(axis=0))
            if treated_columns.size:
                return values[:, treated_columns[:1]]
        elif len(names) == 1:
            return values
        raise DataException(
            "The treatment produced by the formula must be one 0/1 or boolean "
            f"column, but it produced the columns {names}. A text or categorical "
            "treatment gets one column per level, and a boolean treatment needs "
            "a column coded 1 for True and 0 for False. Recode it as 0/1 or "
            'boolean, for example with I(group == "treated") as the left-hand '
            "side."
        )

    def _fit_inputs(self) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Return ``(X, y, coords)`` for the backend build step.

        The propensity model's ``y`` is the observed treatment vector: the
        propensity score is trained to predict treatment assignment. The
        base-class lifecycle then drives :meth:`build`,
        :meth:`sample_prior_predictive`, and :meth:`fit` through
        :class:`~causalpy.pymc_models.PropensityScore`.
        """
        return self.X, self.t, self.coords

    def input_validation(self) -> None:
        """Validate the input data and model formula for correctness.

        Checks that the ``outcome_variable`` exists in ``self.data`` and that
        the treatment values produced by the formula are binary. Note that a
        constant (single-value) treatment passes this check without error but
        may cause downstream estimators to fail or produce undefined results.

        Raises
        ------
        DataException
            If the outcome variable is missing from the data or if the
            formula produces treatment values other than zero and one.
        """
        if self.outcome_variable not in self.data.columns:
            raise DataException(
                f"Outcome variable '{self.outcome_variable}' must be available "
                "in the data to be re-weighted."
            )
        if not set(np.unique(self.t)).issubset({0, 1}):
            raise DataException(
                "The treatment values produced by the formula must be 0-1 binary."
            )

    def _prepare_ps(self, ps: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        """Check for extreme propensity scores and clip them for numerical stability.

        Parameters
        ----------
        ps : numpy.ndarray
            Raw propensity scores for each observation, expected in [0, 1].
        eps : float, optional
            Clipping tolerance.  Scores are capped to the interval
            ``[eps, 1 - eps]``.  Defaults to 1e-6.

        Returns
        -------
        numpy.ndarray
            Clipped propensity scores in ``[eps, 1 - eps]``.

        Warns
        -----
        UserWarning
            If any scores fall outside ``[eps, 1 - eps]`` before clipping.
        """
        if np.any((ps < eps) | (ps > 1 - eps)):
            warnings.warn(
                f"Extreme propensity scores detected (outside [{eps}, {1 - eps}]). "
                "Capping values to prevent numerical instability.",
                UserWarning,
                stacklevel=2,
            )
        return np.clip(ps, eps, 1 - eps)

    @staticmethod
    def _extract_propensity_draws(idata: xr.DataTree) -> xr.DataArray:
        """Return posterior propensity draws regardless of ArviZ's container type."""
        try:
            extracted = az.extract(idata, var_names="p", combined=True)
        except KeyError as err:
            raise KeyError(
                "Posterior propensity score variable 'p' was not found."
            ) from err
        if isinstance(extracted, xr.Dataset):
            if "p" in extracted:
                return extracted["p"]
        elif extracted.name == "p":
            return extracted
        raise KeyError("Posterior propensity score variable 'p' was not found.")

    def make_robust_adjustments(
        self, ps: np.ndarray
    ) -> tuple[pd.Series, pd.Series, int, int]:
        """Compute inverse-propensity-weighted outcomes using the robust (Horvitz-Thompson) scheme.

        This estimator is discussed in Aronow and Miller's
        *Foundations of Agnostic Statistics* as being related to the
        Horvitz-Thompson method.

        Parameters
        ----------
        ps : numpy.ndarray
            Propensity scores for each observation.

        Returns
        -------
        tuple[:class:`pandas.Series`, :class:`pandas.Series`, int, int]
            A tuple of ``(weighted_outcome0, weighted_outcome1, n_ntrt, n_trt)``
            where the weighted outcomes are the IPW-adjusted outcome values for the
            control and treated groups, and ``n_ntrt`` / ``n_trt`` are the
            corresponding group sizes used for normalisation.
        """
        ps = self._prepare_ps(ps)  # <--- Safety Check
        X = pd.DataFrame(self.X, columns=self.labels)
        X["ps"] = ps
        X[self.outcome_variable] = np.asarray(self.y)
        t = self.t.flatten()
        p_of_t = np.mean(t)
        X["i_ps"] = np.where(t == 1, (p_of_t / X["ps"]), (1 - p_of_t) / (1 - X["ps"]))
        n_ntrt = X[t == 0].shape[0]
        n_trt = X[t == 1].shape[0]
        outcome_trt = X[t == 1][self.outcome_variable]
        outcome_ntrt = X[t == 0][self.outcome_variable]
        i_propensity0 = X[t == 0]["i_ps"]
        i_propensity1 = X[t == 1]["i_ps"]
        weighted_outcome1 = outcome_trt * i_propensity1
        weighted_outcome0 = outcome_ntrt * i_propensity0
        return weighted_outcome0, weighted_outcome1, n_ntrt, n_trt

    def make_raw_adjustments(
        self, ps: np.ndarray
    ) -> tuple[pd.Series, pd.Series, int, int]:
        """Compute inverse-propensity-weighted outcomes using the raw (basic) scheme.

        This is the simplest form of inverse propensity weighting, as discussed
        in Aronow and Miller's *Foundations of Agnostic Statistics*.  Each
        observation is weighted by the reciprocal of its propensity score (or
        ``1 - ps`` for the control group).

        Parameters
        ----------
        ps : numpy.ndarray
            Propensity scores for each observation.

        Returns
        -------
        tuple[:class:`pandas.Series`, :class:`pandas.Series`, int, int]
            A tuple of ``(weighted_outcome0, weighted_outcome1, n_ntrt, n_trt)``
            where the weighted outcomes are the IPW-adjusted outcome values for the
            control and treated groups.  ``n_ntrt`` and ``n_trt`` are both equal
            to the total number of observations (the raw scheme normalises by
            the full sample size).
        """
        ps = self._prepare_ps(ps)  # <--- Safety Check
        X = pd.DataFrame(self.X, columns=self.labels)
        X["ps"] = ps
        X[self.outcome_variable] = np.asarray(self.y)
        t = self.t.flatten()
        X["ps"] = np.where(t, X["ps"], 1 - X["ps"])
        X["i_ps"] = 1 / X["ps"]
        n_ntrt = n_trt = len(X)
        outcome_trt = X[t == 1][self.outcome_variable]
        outcome_ntrt = X[t == 0][self.outcome_variable]
        i_propensity0 = X[t == 0]["i_ps"]
        i_propensity1 = X[t == 1]["i_ps"]
        weighted_outcome1 = outcome_trt * i_propensity1
        weighted_outcome0 = outcome_ntrt * i_propensity0
        return weighted_outcome0, weighted_outcome1, n_ntrt, n_trt

    def make_overlap_adjustments(
        self, ps: np.ndarray
    ) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
        """Compute inverse-propensity-weighted outcomes using the overlap scheme.

        This weighting scheme was adapted from Lucy D’Agostino McGowan’s blog
        on propensity score weights, referenced in the primary CausalPy
        explainer notebook.  Overlap weights target the population for which
        there is clinical equipoise (i.e., where propensity scores are near
        0.5), reducing sensitivity to extreme scores.

        Parameters
        ----------
        ps : numpy.ndarray
            Propensity scores for each observation.

        Returns
        -------
        tuple[:class:`pandas.Series`, :class:`pandas.Series`, :class:`pandas.Series`, :class:`pandas.Series`]
            A tuple of ``(weighted_outcome0, weighted_outcome1, n_ntrt, n_trt)``
            where the weighted outcomes and normalisation terms are all
            ``pd.Series`` (unlike the raw/robust schemes which return integer
            counts).
        """
        ps = self._prepare_ps(ps)  # <--- Safety Check
        X = pd.DataFrame(self.X, columns=self.labels)
        X["ps"] = ps
        X[self.outcome_variable] = np.asarray(self.y)
        t = self.t.flatten()
        X["i_ps"] = np.where(t, (1 - X["ps"]) * t, X["ps"] * (1 - t))
        n_ntrt = (1 - t[t == 0]) * X[t == 0]["i_ps"]
        n_trt = t[t == 1] * X[t == 1]["i_ps"]
        outcome_trt = X[t == 1][self.outcome_variable]
        outcome_ntrt = X[t == 0][self.outcome_variable]
        i_propensity0 = X[t == 0]["i_ps"]
        i_propensity1 = X[t == 1]["i_ps"]
        weighted_outcome1 = t[t == 1] * outcome_trt * i_propensity1
        weighted_outcome0 = (1 - t[t == 0]) * outcome_ntrt * i_propensity0
        return weighted_outcome0, weighted_outcome1, n_ntrt, n_trt

    def make_doubly_robust_adjustment(
        self, ps: np.ndarray
    ) -> tuple[pd.Series, pd.Series, None, None]:
        """Compute doubly-robust adjusted outcomes.

        The doubly-robust weighting scheme is discussed in Aronow and Miller's
        *Foundations of Agnostic Statistics*.  This implementation fixes the
        outcome model to ordinary least squares (OLS), so the compromise
        between the outcome model and the propensity model is always performed
        with a linear regression. Outcome regressions use
        ``fit_intercept=False``: Patsy supplies the intercept when the
        propensity formula includes one, and a second scikit-learn intercept
        would change the contrast when it does not.

        Parameters
        ----------
        ps : numpy.ndarray
            Propensity scores for each observation.

        Returns
        -------
        tuple[:class:`pandas.Series`, :class:`pandas.Series`, None, None]
            A tuple of ``(weighted_outcome0, weighted_outcome1, None, None)``.
            The two ``None`` values are returned for interface consistency with
            the other adjustment methods; no explicit group sizes are needed
            because the doubly-robust estimator averages over all observations.
        """
        ps = self._prepare_ps(ps)  # <--- Safety Check
        X = pd.DataFrame(self.X, columns=self.labels)
        X["ps"] = ps
        t = self.t.flatten()
        outcome = np.asarray(self.y).reshape(-1)
        m0 = sk_lin_reg(fit_intercept=False).fit(
            X[t == 0].astype(float), outcome[t == 0]
        )
        m1 = sk_lin_reg(fit_intercept=False).fit(
            X[t == 1].astype(float), outcome[t == 1]
        )
        m0_pred = m0.predict(X)
        m1_pred = m1.predict(X)
        ## Compromise between outcome and treatment assignment model
        weighted_outcome0 = (1 - t) * (outcome - m0_pred) / (1 - X["ps"]) + m0_pred
        weighted_outcome1 = t * (outcome - m1_pred) / X["ps"] + m1_pred
        return weighted_outcome0, weighted_outcome1, None, None

    def _compute_ate_robust(
        self, ps: np.ndarray
    ) -> tuple[float | np.floating, float | np.floating, float | np.floating]:
        """Compute ATE using the robust (Horvitz-Thompson) weighting scheme.

        Parameters
        ----------
        ps : numpy.ndarray
            Propensity scores for each observation.

        Returns
        -------
        tuple
            A tuple of (ate, trt, ntrt) where:

            - ate: Average Treatment Effect
            - trt: Weighted mean outcome for treated group
            - ntrt: Weighted mean outcome for non-treated group
        """
        (
            weighted_outcome_ntrt,
            weighted_outcome_trt,
            n_ntrt,
            n_trt,
        ) = self.make_robust_adjustments(ps)
        ntrt = weighted_outcome_ntrt.sum() / n_ntrt
        trt = weighted_outcome_trt.sum() / n_trt
        ate = trt - ntrt
        return ate, trt, ntrt

    def _compute_ate_raw(
        self, ps: np.ndarray
    ) -> tuple[float | np.floating, float | np.floating, float | np.floating]:
        """Compute ATE using the raw inverse propensity weighting scheme.

        Parameters
        ----------
        ps : numpy.ndarray
            Propensity scores for each observation.

        Returns
        -------
        tuple
            A tuple of (ate, trt, ntrt) where:

            - ate: Average Treatment Effect
            - trt: Weighted mean outcome for treated group
            - ntrt: Weighted mean outcome for non-treated group
        """
        (
            weighted_outcome_ntrt,
            weighted_outcome_trt,
            n_ntrt,
            n_trt,
        ) = self.make_raw_adjustments(ps)
        ntrt = weighted_outcome_ntrt.sum() / n_ntrt
        trt = weighted_outcome_trt.sum() / n_trt
        ate = trt - ntrt
        return ate, trt, ntrt

    def _compute_ate_overlap(
        self, ps: np.ndarray
    ) -> tuple[float | np.floating, float | np.floating, float | np.floating]:
        """Compute ATE using the overlap weighting scheme.

        Parameters
        ----------
        ps : numpy.ndarray
            Propensity scores for each observation.

        Returns
        -------
        tuple
            A tuple of (ate, trt, ntrt) where:

            - ate: Average Treatment Effect
            - trt: Weighted mean outcome for treated group
            - ntrt: Weighted mean outcome for non-treated group
        """
        (
            weighted_outcome_ntrt,
            weighted_outcome_trt,
            n_ntrt,
            n_trt,
        ) = self.make_overlap_adjustments(ps)
        ntrt = np.sum(weighted_outcome_ntrt) / np.sum(n_ntrt)
        trt = np.sum(weighted_outcome_trt) / np.sum(n_trt)
        ate = trt - ntrt
        return ate, trt, ntrt

    def _compute_ate_doubly_robust(
        self, ps: np.ndarray
    ) -> tuple[float | np.floating, float | np.floating, float | np.floating]:
        """Compute ATE using the doubly robust weighting scheme.

        Parameters
        ----------
        ps : numpy.ndarray
            Propensity scores for each observation.

        Returns
        -------
        tuple
            A tuple of (ate, trt, ntrt) where:

            - ate: Average Treatment Effect
            - trt: Weighted mean outcome for treated group
            - ntrt: Weighted mean outcome for non-treated group
        """
        (
            weighted_outcome_ntrt,
            weighted_outcome_trt,
            _n_ntrt,
            _n_trt,
        ) = self.make_doubly_robust_adjustment(ps)
        trt = np.mean(weighted_outcome_trt)
        ntrt = np.mean(weighted_outcome_ntrt)
        ate = trt - ntrt
        return ate, trt, ntrt

    def get_ate(
        self, i: int, idata: xr.DataTree, method: str = "doubly_robust"
    ) -> list[float | np.floating]:
        """Compute the Average Treatment Effect for a single posterior sample.

        Post-processes the sample posterior distribution for propensity scores,
        one sample at a time, using the specified weighting method.

        Parameters
        ----------
        i : int
            Index of the posterior sample to process.
        idata : xarray.DataTree
            DataTree containing the posterior samples, including the propensity score variable ``p``.
        method : str, optional
            Weighting scheme to use. One of 'robust', 'raw', 'overlap',
            or 'doubly_robust'. Defaults to 'doubly_robust'. An unknown value raises ``ValueError``.

        Returns
        -------
        list[float]
            A list of [ate, trt, ntrt] where:

            - ate: Average Treatment Effect
            - trt: Weighted mean outcome for treated group
            - ntrt: Weighted mean outcome for non-treated group
        """
        if method not in ("robust", "raw", "overlap", "doubly_robust"):
            raise ValueError(
                "method must be one of 'robust', 'raw', 'overlap', or "
                f"'doubly_robust', got {method!r}."
            )
        # IPW estimand is computed per-draw from propensity draws;
        # posterior-only helpers.
        self._resolve_group("posterior")
        ps = idata["posterior"]["p"].stack(z=("chain", "draw"))[:, i].values

        ate_methods = {
            "robust": self._compute_ate_robust,
            "raw": self._compute_ate_raw,
            "overlap": self._compute_ate_overlap,
            "doubly_robust": self._compute_ate_doubly_robust,
        }

        ate, trt, ntrt = ate_methods[method](ps)

        return [ate, trt, ntrt]

    def plot(
        self,
        *,
        group: Literal["prior", "posterior"] = "posterior",
        show: bool = True,
        legend_kwargs: dict[str, Any] | None = None,
    ) -> None:
        """Plot the results.

        Parameters
        ----------
        group : {"prior", "posterior"}, default "posterior"
            Reserved for the common read contract; this plot is not implemented.
        show : bool
            Reserved; ignored. Defaults to ``True``.
        legend_kwargs : dict, optional
            Reserved; ignored.

        Raises
        ------
        NotImplementedError
            Always; call :meth:`plot_ate` or :meth:`plot_balance_ecdf`
            instead.

        Notes
        -----
        Inverse propensity weighting does not expose a unified ``plot()``
        view; instead, use the dedicated diagnostics
        :meth:`plot_ate` (treatment-effect distribution) and
        :meth:`plot_balance_ecdf` (covariate-balance ECDF). This stub
        exists so every experiment subclass offers an explicit,
        kwarg-only ``plot()`` signature
        (issue `#886 <https://github.com/pymc-labs/CausalPy/issues/886>`_).

        Both diagnostics are posterior-only: they render posterior
        propensity draws and require :meth:`fit` first.
        """
        raise NotImplementedError(
            "InversePropensityWeighting does not implement a unified plot(). "
            "Use plot_ate() for the treatment-effect distribution or "
            "plot_balance_ecdf() for the covariate-balance ECDF."
        )

    def plot_ate(
        self,
        idata: xr.DataTree | None = None,
        method: str | None = None,
        prop_draws: int = 100,
        ate_draws: int = 300,
    ) -> tuple[plt.Figure, list[plt.Axes]]:
        """Plot the Average Treatment Effect and propensity score distributions.

        Produces a three-panel figure:

        * **Top panel** -- Weighted and unweighted histograms of posterior
          propensity scores for treated and control groups, drawn from
          ``prop_draws`` posterior samples.  The ``"raw"`` method shows
          unweighted counts; ``"overlap"`` uses overlap weights; all other
          methods (``"robust"``, ``"doubly_robust"``) share a common
          IPW-weighted histogram branch.
        * **Bottom-left panel** -- Histograms of the reweighted potential
          outcomes E[Y(1)] and E[Y(0)].
        * **Bottom-right panel** -- Histogram of the ATE distribution with a
          vertical line at its posterior mean.

        Parameters
        ----------
        idata : xarray.DataTree | None, optional
            DataTree with posterior propensity-score samples. If ``None``,
            uses the fitted model backend's DataTree.
        method : str | None, optional
            Weighting scheme to apply.  One of ``'robust'``, ``'raw'``,
            ``'overlap'``, or ``'doubly_robust'``.  If ``None``, falls back
            to ``self.weighting_scheme``.  An unknown value raises ``ValueError`` from :meth:`get_ate`.
        prop_draws : int, optional
            Number of posterior draws used for the propensity score histogram.
            Defaults to 100.
        ate_draws : int, optional
            Number of posterior draws used to compute ATE samples.
            Defaults to 300.

        Returns
        -------
        tuple of :class:`~matplotlib.figure.Figure` and list of :class:`~matplotlib.axes.Axes`
            The matplotlib Figure and a list of three Axes objects.
        """
        # IPW estimand is computed per-draw from propensity draws;
        # posterior-only helpers.
        self._resolve_group("posterior")
        if idata is None:
            idata = self._model_backend.require_idata()
        if method is None:
            method = self.weighting_scheme
        propensity_draws = self._extract_propensity_draws(idata)

        def _plot_weights(bins, top0, top1, ax, color="population"):
            colors_dict = {
                "population": ["orange", "skyblue", 0.6],
                "pseudo_population": ["grey", "grey", 0.1],
            }

            ax.axhline(0, c="gray", linewidth=1)
            bin_widths = np.diff(bins)
            bin_centers = bins[:-1] + bin_widths / 2
            bars0 = ax.bar(
                bin_centers,
                top0,
                width=bin_widths,
                facecolor=colors_dict[color][0],
                alpha=colors_dict[color][2],
            )
            bars1 = ax.bar(
                bin_centers,
                -top1,
                width=bin_widths,
                facecolor=colors_dict[color][1],
                alpha=colors_dict[color][2],
            )

            for bars in (bars0, bars1):
                for bar in bars:
                    bar.set_edgecolor("black")

        def _make_hists(i, axs, method=method):
            p_i = self._prepare_ps(propensity_draws.isel(sample=i).values)
            if method == "raw":
                weight0 = 1 / (1 - p_i[self.t.flatten() == 0])
                weight1 = 1 / (p_i[self.t.flatten() == 1])
            elif method == "overlap":
                t = self.t.flatten()
                weight1 = (1 - p_i[t == 1]) * t[t == 1]
                weight0 = p_i[t == 0] * (1 - t[t == 0])
            else:
                t = self.t.flatten()
                p_of_t = np.mean(t)
                weight1 = p_of_t / p_i[t == 1]
                weight0 = (1 - p_of_t) / (1 - p_i[t == 0])
            bins = np.arange(0, 1.005, 0.005)
            top0, _ = np.histogram(p_i[self.t.flatten() == 0], bins=bins)
            top1, _ = np.histogram(p_i[self.t.flatten() == 1], bins=bins)
            _plot_weights(bins, top0, top1, axs[0])
            observation_peak = max(top0.max(), top1.max())
            top0, _ = np.histogram(
                p_i[self.t.flatten() == 0], bins=bins, weights=weight0
            )
            top1, _ = np.histogram(
                p_i[self.t.flatten() == 1], bins=bins, weights=weight1
            )
            _plot_weights(bins, top0, top1, axs[0], color="pseudo_population")
            return observation_peak

        mosaic = """AAAAAA
                    BBBBCC"""

        fig, mosaic_axes = plt.subplot_mosaic(mosaic, figsize=(20, 13))
        # Keyed by mosaic label; the panels are used positionally from here on.
        axs = [mosaic_axes[k] for k in mosaic_axes]
        axs[0].axvline(
            0.1, linestyle="--", label="Low Extreme Propensity Scores", color="black"
        )
        axs[0].axvline(
            0.9, linestyle="--", label="Hi Extreme Propensity Scores", color="black"
        )
        axs[0].set_title(
            "Weighted and Unweighted Draws from the Posterior \n  Propensity Scores Distribution",
            fontsize=20,
        )
        axs[0].set_ylabel("Counts of Observations")
        axs[0].set_xlabel("Propensity Scores")
        custom_lines = [
            Line2D([0], [0], color="skyblue", lw=2),
            Line2D([0], [0], color="orange", lw=2),
            Line2D([0], [0], color="grey", lw=2),
            Line2D([0], [0], color="black", lw=2, linestyle="--"),
        ]

        axs[0].legend(
            custom_lines,
            ["Treatment PS", "Control PS", "Weighted Pseudo Population", "Extreme PS"],
        )

        peaks = [_make_hists(i, axs) for i in range(prop_draws)]
        # Clipped extreme propensity scores give finite but enormous IPW weights,
        # so the pseudo population mass can exceed the observation counts by
        # orders of magnitude. On a linear axis that flattens the propensity
        # score distribution to invisibility (issue #645). Anchoring a symmetric
        # log scale at the observation-count peak keeps the counts linear and
        # compresses only the mass above them, so well-behaved weights render
        # essentially as before while inflated weights stay on the same panel.
        axs[0].set_yscale("symlog", linthresh=max(max(peaks, default=0), 1))
        ate_df = pd.DataFrame(
            [self.get_ate(i, idata, method=method) for i in range(ate_draws)],
            columns=["ATE", "Y(1)", "Y(0)"],
        )
        axs[1].hist(
            ate_df["Y(1)"],
            label="E(Y(1))",
            ec="black",
            bins=10,
            alpha=0.6,
            color="skyblue",
        )
        axs[1].hist(
            ate_df["Y(0)"],
            label="E(Y(0))",
            ec="black",
            bins=10,
            alpha=0.6,
            color="orange",
        )
        axs[1].legend()
        axs[1].set_xlabel(self.outcome_variable)
        axs[1].set_title(
            f"The Outcomes \n Under the {method} re-weighting scheme", fontsize=20
        )
        axs[2].hist(
            ate_df["ATE"],
            label="ATE",
            ec="black",
            bins=10,
            color="grey",
            alpha=0.6,
        )
        axs[2].set_xlabel("Difference")
        axs[2].axvline(ate_df["ATE"].mean(), label="E(ATE)")
        axs[2].legend()
        axs[2].set_title("Average Treatment Effect", fontsize=20)

        return fig, axs

    def weighted_percentile(
        self, data: np.ndarray, weights: np.ndarray, perc: float
    ) -> float:
        """Compute a weighted percentile of the data.

        Sorts ``data`` and ``weights`` together, builds a weighted empirical
        CDF, and linearly interpolates to find the value at the requested
        percentile.

        Parameters
        ----------
        data : numpy.ndarray
            One-dimensional array of data values.
        weights : numpy.ndarray
            Non-negative weights corresponding to each element of ``data``.
        perc : float
            Desired percentile expressed as a fraction in ``[0, 1]``
            (e.g., 0.5 for the median).

        Returns
        -------
        float
            The interpolated data value at the given weighted percentile.

        Raises
        ------
        ValueError
            If ``perc`` is not between 0 and 1.
        """
        if not (0 <= perc <= 1):
            raise ValueError("Percentile must be between 0 and 1.")
        ix = np.argsort(data)
        data = data[ix]  # sort data
        weights = weights[ix]  # sort weights
        cdf = (np.cumsum(weights) - 0.5 * weights) / np.sum(
            weights
        )  # 'like' a CDF function
        return np.interp(perc, cdf, data)

    def plot_balance_ecdf(
        self,
        covariate: str,
        idata: xr.DataTree | None = None,
        weighting_scheme: str | None = None,
    ) -> tuple[plt.Figure, list[plt.Axes]]:
        """Plot the empirical CDF of a covariate before and after IPW adjustment.

        Produces a two-panel figure comparing the raw (unweighted) ECDFs of
        the treated and control groups with the reweighted ECDFs.  This serves
        as a visual balance diagnostic: well-balanced covariates should show
        overlapping ECDFs in the right-hand panel.

        Parameters
        ----------
        covariate : str
            Name of the covariate column (must be one of the model's design
            matrix labels) to check for balance.
        idata : xarray.DataTree | None, optional
            DataTree with posterior propensity-score samples. If ``None``,
            uses the fitted model backend's DataTree.
        weighting_scheme : str | None, optional
            Weighting scheme to apply.  One of ``'raw'``, ``'robust'``, or
            ``'overlap'``.  Any other value, including ``'doubly_robust'``, uses the overlap weights.  If ``None``, falls back to ``self.weighting_scheme``.

        Returns
        -------
        tuple of :class:`~matplotlib.figure.Figure` and list of :class:`~matplotlib.axes.Axes`
            The matplotlib Figure and a list of two Axes objects (raw ECDF on
            the left, weighted ECDF on the right).
        """
        # IPW estimand is computed per-draw from propensity draws;
        # posterior-only helpers.
        self._resolve_group("posterior")
        if idata is None:
            idata = self._model_backend.require_idata()
        if weighting_scheme is None:
            weighting_scheme = self.weighting_scheme

        propensity_draws = self._extract_propensity_draws(idata)
        ps = self._prepare_ps(propensity_draws.mean(dim="sample").values)
        X = pd.DataFrame(self.X, columns=self.labels)
        X["ps"] = ps
        t = self.t.flatten()
        if weighting_scheme == "raw":
            w1 = 1 / ps[t == 1]
            w0 = 1 / (1 - ps[t == 0])
        elif weighting_scheme == "robust":
            p_of_t = np.mean(t)
            w1 = p_of_t / (ps[t == 1])
            w0 = (1 - p_of_t) / (1 - ps[t == 0])
        else:
            w1 = (1 - ps[t == 1]) * t[t == 1]
            w0 = ps[t == 0] * (1 - t[t == 0])
        fig, axs = plt.subplots(1, 2, figsize=(20, 6))
        raw_trt = [
            self.weighted_percentile(
                X[t == 1][covariate].values, np.ones(len(X[t == 1])), p
            )
            for p in np.linspace(0, 1, 1000)
        ]
        raw_ntrt = [
            self.weighted_percentile(
                X[t == 0][covariate].values, np.ones(len(X[t == 0])), p
            )
            for p in np.linspace(0, 1, 1000)
        ]
        w_trt = [
            self.weighted_percentile(X[t == 1][covariate].values, w1, p)
            for p in np.linspace(0, 1, 1000)
        ]
        w_ntrt = [
            self.weighted_percentile(X[t == 0][covariate].values, w0, p)
            for p in np.linspace(0, 1, 1000)
        ]
        axs[0].plot(
            np.linspace(0, 1, 1000), raw_trt, color="skyblue", label="Raw Treated"
        )
        axs[0].plot(
            np.linspace(0, 1, 1000), raw_ntrt, color="orange", label="Raw Control"
        )
        axs[0].set_title(f"ECDF \n Raw: {covariate}")
        axs[1].set_title(
            f"ECDF \n Weighted {weighting_scheme} adjustment for {covariate}"
        )
        axs[1].plot(
            np.linspace(0, 1, 1000), w_trt, color="skyblue", label="Reweighted Treated"
        )
        axs[1].plot(
            np.linspace(0, 1, 1000),
            w_ntrt,
            color="orange",
            label="Reweighted Control",
        )
        axs[1].set_xlabel("Quantiles")
        axs[0].set_xlabel("Quantiles")
        axs[1].legend()
        axs[0].legend()
        return fig, list(axs)

    def effect_summary(
        self,
        *,
        group: Literal["prior", "posterior"] = "posterior",
    ) -> NoReturn:
        """Raise because unified effect summaries are unavailable.

        Parameters
        ----------
        group : {"prior", "posterior"}, default "posterior"
            Accepted first among the keyword-only parameters for base-contract
            parity; these experiments implement no effect summary.

        Raises
        ------
        NotImplementedError
            Inverse-propensity-weighting experiments do not implement a unified
            decision-ready effect summary.
        """
        raise NotImplementedError(
            "effect_summary is not yet implemented for "
            "InversePropensityWeighting experiments."
        )
