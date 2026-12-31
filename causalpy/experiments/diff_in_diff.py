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
"""Difference in differences."""

from dataclasses import replace
from typing import Any, Literal

import numpy as np
import seaborn as sns
import xarray as xr
from matplotlib import pyplot as plt
from patsy import ModelDesc
from sklearn.base import RegressorMixin

from causalpy.constants import HDI_PROB, LEGEND_FONT_SIZE
from causalpy.custom_exceptions import (
    DataException,
    FormulaException,
)
from causalpy.experiments._response_type import (
    check_response_type,
    finish_response_plot,
    quantity_for,
)
from causalpy.experiments._results import CoefficientResult, GroupComparisonScenario
from causalpy.experiments.model_adapter import build_coords
from causalpy.formula_utils import build_design_matrices, build_formula_matrices
from causalpy.input_data import DataFrameLike, to_pandas
from causalpy.plot_utils import (
    _PosteriorPlotStyle,
    has_posterior_draws,
    plot_posterior_over_x,
)
from causalpy.pymc_models import LinearRegression, PyMCModel
from causalpy.reporting import (
    EffectSummary,
    _compute_statistics_did_ols,
    _effect_summary_did,
    _generate_prose_did_ols,
    _generate_table_did_ols,
)
from causalpy.utils import (
    _as_scalar,
    _is_variable_dummy_coded,
    convert_to_string,
    round_num,
)

from .base import BaseExperiment


class DifferenceInDifferences(BaseExperiment[CoefficientResult]):
    """A class to analyse data from Difference in Difference settings.

    .. note::

        There is no pre/post intervention data distinction for DiD, we fit
        all the data available.

    Parameters
    ----------
    data : dataframe-like
        Any eager dataframe Narwhals supports, such as pandas, Polars, or
        PyArrow. Converted to pandas internally.
    formula : str
        A statistical model formula.
    time_variable_name : str
        Name of the data column for the time variable.
    group_variable_name : str
        Name of the data column for the group variable.
    post_treatment_variable_name : str, optional
        Name of the data column indicating the post-treatment period.
        Must be coded 0/1 or boolean; ``1`` and ``True`` are the post period.
        Defaults to "post_treatment".
    model : PyMCModel or RegressorMixin, optional
        A PyMC model for difference in differences. Defaults to
        LinearRegression.

    Notes
    -----
    **Estimate extraction**

    Both Bayesian and OLS backends store the fitted group-by-post interaction coefficient as ``causal_impact``. The class also constructs treated-post counterfactual predictions for visualization by setting that interaction term to zero, but those predictions do not determine the reported scalar effect. In an additive identity-link model, the coefficient and the corresponding predicted contrast are algebraically identical.

    Lazy lifecycle: construction only validates inputs and builds design
    matrices — nothing is sampled. Call :meth:`fit` to draw posterior
    samples (and :meth:`sample_prior_predictive` for prior predictive
    checks); read methods such as :meth:`plot`, :meth:`summary`, and
    :meth:`effect_summary` require the corresponding draw group.

    Examples
    --------
    >>> import causalpy as cp
    >>> df = cp.load_data("did")
    >>> seed = 42
    >>> result = cp.DifferenceInDifferences(
    ...     df,
    ...     formula="y ~ 1 + group*post_treatment",
    ...     time_variable_name="t",
    ...     group_variable_name="group",
    ...     model=cp.pymc_models.LinearRegression(
    ...         sample_kwargs={
    ...             "target_accept": 0.95,
    ...             "random_seed": seed,
    ...             "progressbar": False,
    ...         }
    ...     ),
    ... ).fit()
    """

    supports_ols = True
    supports_bayes = True
    _default_model_class = LinearRegression

    def __init__(
        self,
        data: DataFrameLike,
        formula: str,
        time_variable_name: str,
        group_variable_name: str,
        post_treatment_variable_name: str = "post_treatment",
        model: PyMCModel | RegressorMixin | None = None,
    ) -> None:
        super().__init__(model=model)
        # to_pandas returns a copy, so index metadata is normalized on an owned frame rather than the caller's.
        pandas_data = to_pandas(data)
        pandas_data.index.name = "obs_ind"
        self.data = pandas_data
        self.expt_type = "Difference in Differences"
        self.formula = formula
        self.time_variable_name = time_variable_name
        self.group_variable_name = group_variable_name
        self.post_treatment_variable_name = post_treatment_variable_name
        self.input_validation()
        self._build_design_matrices()
        self._prepare_data()

    def _build_design_matrices(self) -> None:
        """Build design matrices from formula and data using patsy."""
        y, X = build_formula_matrices(self.formula, self.data)
        self._y_design_info = y.design_info
        self._x_design_info = X.design_info
        self.labels = X.design_info.column_names
        self._y_raw, self._X_raw = np.asarray(y), np.asarray(X)
        self.outcome_variable_name = y.design_info.column_names[0]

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

    def _fit_inputs(
        self,
    ) -> tuple[xr.DataArray, xr.DataArray, dict[str, Any]]:
        """Return the design matrices and coordinates for build."""
        X = self.design["X"]
        return (
            X,
            self.design["y"],
            build_coords(self.labels, X.shape[0]),
        )

    def _finalize(self, group: Literal["prior", "posterior"]) -> None:
        """Compute the group's result bundle from its draws and assign it.

        The body is the historical ``algorithm()`` prediction and contrast
        stage with the draw group threaded through prediction and
        coefficient reads. The three scenario frames are deterministic
        functions of the data and formula; only their predictions carry
        the requested draw group.
        """
        # predicted outcome for control group
        x_pred_control = (
            self.data
            # just the untreated group
            .query(f"{self.group_variable_name} == 0")
            # drop the outcome variable
            .drop(self.outcome_variable_name, axis=1)
            # We may have multiple units per time point, we only want one time point
            .groupby(self.time_variable_name, observed=True)
            .first()
            .reset_index()
        )
        if x_pred_control.empty:
            raise ValueError("x_pred_control is empty")
        (new_x,) = build_design_matrices([self._x_design_info], x_pred_control)
        y_pred_control = self._model_backend.predict(np.asarray(new_x), group=group)

        # predicted outcome for treatment group
        x_pred_treatment = (
            self.data
            # just the treated group
            .query(f"{self.group_variable_name} == 1")
            # drop the outcome variable
            .drop(self.outcome_variable_name, axis=1)
            # We may have multiple units per time point, we only want one time point
            .groupby(self.time_variable_name, observed=True)
            .first()
            .reset_index()
        )
        if x_pred_treatment.empty:
            raise ValueError("x_pred_treatment is empty")
        (new_x,) = build_design_matrices([self._x_design_info], x_pred_treatment)
        y_pred_treatment = self._model_backend.predict(np.asarray(new_x), group=group)

        # predicted outcome for counterfactual. This is given by removing the influence
        # of the interaction term between the group and the post_treatment variable
        treated = self.data.query(f"{self.group_variable_name} == 1")
        # 1 and True are the post period for a dummy-coded column. Do not
        # select with query("... == True"): that expression also matches the
        # numeric code 1, so any other coding would store the wrong period.
        x_pred_counterfactual = (
            treated.loc[treated[self.post_treatment_variable_name].eq(1)]
            # drop the outcome variable
            .drop(self.outcome_variable_name, axis=1)
            # We may have multiple units per time point, we only want one time point
            .groupby(self.time_variable_name, observed=True)
            .first()
            .reset_index()
        )
        if x_pred_counterfactual.empty:
            raise ValueError("x_pred_counterfactual is empty")
        (new_x,) = build_design_matrices(
            [self._x_design_info], x_pred_counterfactual, return_type="dataframe"
        )
        # INTERVENTION: set the interaction term between the group and the
        # post_treatment variable to zero. This is the counterfactual.
        for i, label in enumerate(self.labels):
            if self._is_treatment_interaction(label):
                new_x.iloc[:, i] = 0
        y_pred_counterfactual = self._model_backend.predict(
            np.asarray(new_x), group=group
        )

        # calculate causal impact
        treatment_coefficient = next(
            label for label in self.labels if self._is_treatment_interaction(label)
        )
        causal_impact = self._model_backend.coefficients(group=group).sel(
            coeffs=treatment_coefficient
        )

        bundle = CoefficientResult(
            causal_impact=causal_impact,
            scenario_control=GroupComparisonScenario(
                inputs=x_pred_control, prediction=y_pred_control
            ),
            scenario_treated=GroupComparisonScenario(
                inputs=x_pred_treatment, prediction=y_pred_treatment
            ),
            scenario_counterfactual=GroupComparisonScenario(
                inputs=x_pred_counterfactual, prediction=y_pred_counterfactual
            ),
            score=None,
        )
        self._assign_bundle(group, bundle)

    def input_validation(self) -> None:
        """Validate the input data and model formula for correctness."""
        # Validate formula structure and interaction interaction terms
        self._validate_formula_interaction_terms()

        # Check if post_treatment_variable_name is in data columns
        if self.post_treatment_variable_name not in self.data.columns:
            raise DataException(
                f"Missing required column '{self.post_treatment_variable_name}' in dataset"
            )

        if "unit" not in self.data.columns:
            raise DataException(
                "Require a `unit` column to label unique units. This is used for plotting purposes"  # noqa: E501
            )

        if not _is_variable_dummy_coded(self.data[self.group_variable_name]):
            raise DataException(
                f"""The grouping variable {self.group_variable_name} should be dummy
                coded. Consisting of 0's and 1's only."""
            )
        self._validate_post_treatment_coding()

    def _validate_post_treatment_coding(self) -> None:
        """Require the post-treatment column to be 0/1 or boolean.

        ``1`` and ``True`` are the post period. Any other coding, including
        ``"pre"`` / ``"post"``, is rejected before prediction so the stored
        counterfactual cannot be the wrong period.
        """
        column = self.post_treatment_variable_name
        series = self.data[column]
        if _is_variable_dummy_coded(series):
            return
        observed = sorted(repr(level) for level in set(series))
        raise DataException(
            f"The post-treatment variable '{column}' must be coded 0/1 or "
            f"boolean. Observed levels: {observed}."
        )

    def _validate_formula_interaction_terms(self) -> None:
        """
        Validate that the formula contains exactly one interaction term, that it
        is between the group and post-treatment variables, and that it is not a
        three-way or higher-order interaction.

        Raises FormulaException if no interaction term is found, if more than one
        interaction term is found, if any interaction term has more than 2
        variables, or if the single interaction term does not involve both the
        group and post-treatment variables.
        """
        interaction_terms = [
            term
            for term in ModelDesc.from_formula(self.formula).rhs_termlist
            if len(term.factors) > 1
        ]

        # Check for interaction terms with more than 2 variables
        for term in interaction_terms:
            if len(term.factors) > 2:
                raise FormulaException(
                    f"Formula contains interaction term with more than 2 variables: {term.name()}. "
                    "Three-way or higher-order interactions are not supported as they complicate interpretation of the causal effect."
                )

        if len(interaction_terms) > 1:
            interaction_term_names = [term.name() for term in interaction_terms]
            raise FormulaException(
                f"Formula contains {len(interaction_terms)} interaction terms: {interaction_term_names}. "
                "Multiple interaction terms are not currently supported as they complicate interpretation of the causal effect."
            )

        # A DiD formula must contain exactly one interaction term, and it must be
        # between the group and post-treatment variables: that term is what
        # identifies the causal effect (see `algorithm`, which reads it back off
        # the fitted model). Without this check a formula with no interaction
        # term, or an interaction between unrelated variables, would pass
        # validation and only fail later when `causal_impact` is accessed.
        if len(interaction_terms) == 0 or not (
            self._is_treatment_interaction(interaction_terms[0].name())
        ):
            raise FormulaException(
                "Formula must contain exactly one interaction term between the "
                f"group variable '{self.group_variable_name}' and the "
                f"post-treatment variable '{self.post_treatment_variable_name}' "
                f"(e.g. '{self.group_variable_name}*{self.post_treatment_variable_name}'). "
                "This interaction term identifies the difference-in-differences causal effect."
            )

    def _is_treatment_interaction(self, term: str) -> bool:
        """Whether a term is exactly the group/post-treatment interaction."""
        factors = {
            factor.split("[", maxsplit=1)[0]
            for factor in term.replace("*", ":").split(":")
        }
        return len(factors) == 2 and all(
            any(factor in {name, f"C({name})"} for factor in factors)
            for name in (
                self.group_variable_name,
                self.post_treatment_variable_name,
            )
        )

    def summary(self, round_to: int | None = 2) -> None:
        """Print summary of main results and model coefficients.

        Parameters
        ----------
        round_to : int, optional
            Number of decimals used to round results. Defaults to 2. Use
            ``None`` to return raw numbers.
        """
        print(f"{self.expt_type:=^80}")
        print(f"Formula: {self.formula}")
        print("\nResults:")
        print(self._causal_impact_summary_stat(round_to))
        self.print_coefficients(round_to)

    def _causal_impact_summary_stat(self, round_to: int | None = None) -> str:
        """Computes the mean and credible interval bounds for the causal impact."""
        return f"Causal impact = {convert_to_string(self.result.causal_impact, round_to=round_to)}"

    def _bundle_for_response(
        self,
        bundle: CoefficientResult,
        *,
        response_type: str,
        group: Literal["prior", "posterior"],
    ) -> CoefficientResult:
        """Return ``bundle`` or a copy whose scenario bands use ``y_hat``.

        ``causal_impact`` stays the stored treatment coefficient. The stored
        result is not mutated.
        """
        if check_response_type(response_type) == "expectation":
            return bundle
        quantity = quantity_for(response_type)

        def _predict(frame: Any, *, zero_interaction: bool) -> Any:
            (design,) = build_design_matrices(
                [self._x_design_info],
                frame,
                return_type="dataframe" if zero_interaction else "matrix",
            )
            if zero_interaction:
                for i, label in enumerate(self.labels):
                    if self._is_treatment_interaction(label):
                        design.iloc[:, i] = 0
            return self._model_backend.predict_response(
                X=np.asarray(design), quantity=quantity, group=group
            )

        return replace(
            bundle,
            scenario_control=replace(
                bundle.scenario_control,
                prediction=_predict(
                    bundle.scenario_control.inputs, zero_interaction=False
                ),
            ),
            scenario_treated=replace(
                bundle.scenario_treated,
                prediction=_predict(
                    bundle.scenario_treated.inputs, zero_interaction=False
                ),
            ),
            scenario_counterfactual=replace(
                bundle.scenario_counterfactual,
                prediction=_predict(
                    bundle.scenario_counterfactual.inputs, zero_interaction=True
                ),
            ),
        )

    def plot(
        self,
        *,
        group: Literal["prior", "posterior"] = "posterior",
        round_to: int | None = None,
        ci_prob: float = HDI_PROB,
        kind: Literal["ribbon", "histogram", "spaghetti"] = "ribbon",
        ci_kind: Literal["hdi", "eti"] = "hdi",
        num_samples: int = 50,
        response_type: Literal["expectation", "prediction"] = "expectation",
        show_response_annotation: bool | None = None,
        figsize: tuple[float, float] | None = None,
        show: bool = True,
        legend_kwargs: dict[str, Any] | None = None,
    ) -> tuple[plt.Figure, plt.Axes]:
        """Plot the difference-in-differences results.

        Parameters
        ----------
        group : {"prior", "posterior"}, default "posterior"
            Which draw group to plot. ``"prior"`` renders the reduced
            prior-check panel set — prior-implied control and treatment
            group predictions against the observed data only — and requires
            :meth:`sample_prior_predictive`; ``"posterior"`` (default)
            renders the full layout with the counterfactual and causal
            impact annotation and requires :meth:`fit`.
            The two groups intentionally return different axes layouts.
            Uncertainty styling and ``figsize`` apply to both groups; ``round_to`` only affects posterior annotations.
        round_to : int, optional
            Number of decimals used to round numerical results in the figure
            title. Defaults to ``None``, in which case 2 significant figures
            are used.
        ci_prob : float
            Probability mass of the highest density interval drawn around the
            posterior predictive bands for the control, treatment, and
            counterfactual trajectories. Must be in ``(0, 1]``. Ignored for
            OLS models. Defaults to :data:`~causalpy.constants.HDI_PROB`
            (currently 0.94).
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
            Which quantity the uncertainty bands represent.
            ``"expectation"`` uses the conditional mean ``mu`` and excludes
            observation noise. ``"prediction"`` uses predictive
            ``y_hat`` and includes observation noise. The reported causal
            impact stays the stored treatment coefficient. Point-estimate
            backends reject ``"prediction"``.
        show_response_annotation : bool, optional
            Whether to add a small figure note naming the quantity and, for
            ribbon plots, the interval. ``None`` (default) annotates Bayesian
            ribbon plots and leaves histogram, spaghetti, and point-estimate
            figures unlabeled. ``True`` always annotates; ``False`` never does.
        figsize : tuple of (float, float), optional
            Width and height of the figure in inches, passed to
            :func:`matplotlib.pyplot.subplots`. Defaults to ``None`` (use
            matplotlib's default).
        show : bool
            Whether to automatically display the plot. Defaults to ``True``.
            Set to ``False`` if you want to modify the figure before
            displaying it.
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
            The axes object containing the plot.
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
        round_to: int | None = None,
        ci_prob: float = HDI_PROB,
        kind: Literal["ribbon", "histogram", "spaghetti"] = "ribbon",
        ci_kind: Literal["hdi", "eti"] = "hdi",
        num_samples: int = 50,
        response_type: Literal["expectation", "prediction"] = "expectation",
        show_response_annotation: bool | None = None,
        figsize: tuple[float, float] | None = None,
        **kwargs: Any,
    ) -> tuple[plt.Figure, plt.Axes]:
        """
        Plot the results.

        Consumes the resolved group bundle injected by
        :meth:`~causalpy.experiments.base.BaseExperiment._render_plot`. When the
        scenario prediction containers carry draws, group fits render as uncertainty
        bands with a counterfactual violin/band; point-estimate backends
        (singleton ``chain``/``draw``) get point markers.

        Parameters
        ----------
        group : {"prior", "posterior"}
            ``"prior"`` renders the reduced single-panel prior-check figure
            via :meth:`_plot_prior_checks`; ``"posterior"`` renders the full
            layout.
        round_to : int, optional
            Number of decimals used to round results. Defaults to ``None``, in
            which case 2 significant figures are used.
        ci_prob : float, optional
            Probability mass of the credible interval drawn around the
            posterior predictive bands for the control, treatment, and
            counterfactual trajectories. Must be in ``(0, 1]``. Defaults to
            :data:`~causalpy.constants.HDI_PROB` (currently 0.94).
        figsize : tuple of (float, float), optional
            Width and height of the figure in inches. Defaults to ``None``
            (use matplotlib's default).
        """
        expectation_bundle = self._require_bundle(group)
        bundle = self._bundle_for_response(
            expectation_bundle,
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
                bundle=bundle, style=style, figsize=figsize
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
                has_draws=has_posterior_draws(bundle.scenario_control.prediction),
            )

        y_pred_control = bundle.scenario_control.prediction
        y_pred_treatment = bundle.scenario_treated.prediction
        x_pred_control = bundle.scenario_control.inputs
        x_pred_treatment = bundle.scenario_treated.inputs

        cf = bundle.scenario_counterfactual
        y_pred_counterfactual = cf.prediction
        x_pred_counterfactual = cf.inputs

        with_uncertainty = has_posterior_draws(y_pred_control)

        fig, ax = plt.subplots(figsize=figsize)

        if with_uncertainty:
            # Plot raw data
            sns.scatterplot(
                self.data,
                x=self.time_variable_name,
                y=self.outcome_variable_name,
                hue=self.group_variable_name,
                alpha=1,
                legend=False,
                markers=True,
                ax=ax,
            )

            # Plot model fit to control group
            time_points = x_pred_control[self.time_variable_name].values
            h_line, h_patch = plot_posterior_over_x(
                time_points,
                y_pred_control.isel(treated_units=0),
                ax=ax,
                **style,
                plot_hdi_kwargs={"color": "C0"},
                label="Control group",
            )
            handles = [tuple(h_line) if isinstance(h_line, list) else (h_line, h_patch)]
            labels = ["Control group"]

            # Plot model fit to treatment group
            time_points = x_pred_control[self.time_variable_name].values
            h_line, h_patch = plot_posterior_over_x(
                time_points,
                y_pred_treatment.isel(treated_units=0),
                ax=ax,
                **style,
                plot_hdi_kwargs={"color": "C1"},
                label="Treatment group",
            )
            handles.append(
                tuple(h_line) if isinstance(h_line, list) else (h_line, h_patch)
            )
            labels.append("Treatment group")

            # Plot counterfactual - post-test for treatment group IF no treatment
            # had occurred.
            time_points = x_pred_counterfactual[self.time_variable_name].values
            if len(time_points) == 1:
                violin_data = np.asarray(
                    y_pred_counterfactual.isel(treated_units=0)
                ).reshape(-1)
                parts = ax.violinplot(
                    [violin_data],
                    positions=x_pred_counterfactual[self.time_variable_name].values,
                    showmeans=False,
                    showmedians=False,
                    widths=0.2,
                )
                # violinplot types every entry as a single Collection, but the "bodies" entry is a list of them.
                for pc in parts["bodies"]:  # type: ignore[attr-defined]
                    pc.set_facecolor("C0")
                    pc.set_edgecolor("None")
                    pc.set_alpha(0.5)
            else:
                h_line, h_patch = plot_posterior_over_x(
                    time_points,
                    y_pred_counterfactual.isel(treated_units=0),
                    ax=ax,
                    **style,
                    plot_hdi_kwargs={"color": "C2"},
                    label="Counterfactual",
                )
                handles.append(
                    tuple(h_line) if isinstance(h_line, list) else (h_line, h_patch)
                )
                labels.append("Counterfactual")
        else:
            # Plot raw data
            sns.lineplot(
                self.data,
                x=self.time_variable_name,
                y=self.outcome_variable_name,
                hue="group",
                units="unit",
                estimator=None,
                alpha=0.25,
                ax=ax,
            )
            # Plot model fit to control group
            ax.plot(
                x_pred_control[self.time_variable_name],
                np.squeeze(y_pred_control),
                "o",
                c="C0",
                markersize=10,
                label="model fit (control group)",
            )
            # Plot model fit to treatment group
            ax.plot(
                x_pred_treatment[self.time_variable_name],
                np.squeeze(y_pred_treatment),
                "o",
                c="C1",
                markersize=10,
                label="model fit (treatment group)",
            )
            # Plot counterfactual - post-test for treatment group IF no treatment
            # had occurred.
            ax.plot(
                x_pred_counterfactual[self.time_variable_name],
                np.squeeze(y_pred_counterfactual),
                "go",
                markersize=10,
                label="counterfactual",
            )

        # The labeled arrow is the interaction contrast only for one post
        # period. Match the treated prediction at that post time: obs_ind
        # follows time order, so a fixed index is not the post row. With
        # more than one post period, omit the arrow. causal_impact stays
        # the coefficient. Use the stored expectations for the arrow.
        if len(x_pred_counterfactual) == 1:
            post_time = x_pred_counterfactual[self.time_variable_name].iloc[0]
            treated_at_post = x_pred_treatment[self.time_variable_name].eq(post_time)
            post_position = int(np.flatnonzero(treated_at_post.to_numpy())[0])
            y_pred_treatment_scalar = _as_scalar(
                expectation_bundle.scenario_treated.prediction.isel(
                    obs_ind=post_position
                )
                .mean()
                .data
            )
            y_pred_counterfactual_scalar = _as_scalar(
                expectation_bundle.scenario_counterfactual.prediction.mean().data
            )
            if with_uncertainty:
                # Note that we force to be float to avoid a type error using np.ptp
                # with boolean values
                time_values = np.array(
                    x_pred_treatment[self.time_variable_name].values
                ).astype(float)
                arrow_x = np.max(time_values) + 0.1 * np.ptp(time_values)
                arrow_style = "<-"
            else:
                arrow_x = 1.05
                arrow_style = "<->"
            ax.annotate(
                "",
                xy=(arrow_x, y_pred_counterfactual_scalar),
                xycoords="data",
                xytext=(arrow_x, y_pred_treatment_scalar),
                textcoords="data",
                arrowprops={"arrowstyle": arrow_style, "color": "green", "lw": 3},
            )
            ax.annotate(
                "expected\ncontrast"
                if response_type == "prediction"
                else "causal\nimpact",
                xy=(
                    arrow_x,
                    float(
                        np.mean([y_pred_counterfactual_scalar, y_pred_treatment_scalar])
                    ),
                ),
                xycoords="data",
                xytext=(5, 0),
                textcoords="offset points",
                color="green",
                va="center",
            )

        # formatting
        if with_uncertainty:
            ax.set(
                xticks=x_pred_treatment[self.time_variable_name].values,
                title=f"{self._causal_impact_summary_stat(round_to)} (group-by-post coefficient)",
            )
            ax.legend(
                handles=(h_tuple for h_tuple in handles),
                labels=labels,
                fontsize=LEGEND_FONT_SIZE,
            )
        else:
            causal_impact_value = _as_scalar(bundle.causal_impact)
            ax.set(
                xlim=[-0.05, 1.1],
                xticks=[0, 1],
                xticklabels=["pre", "post"],
                title=f"Group-by-post coefficient = {round_num(causal_impact_value, round_to)}",
            )
            ax.legend(fontsize=LEGEND_FONT_SIZE)
        return finish_response_plot(
            fig,
            ax,
            group=group,
            response_type=response_type,
            ci_prob=ci_prob,
            ci_kind=ci_kind,
            kind=kind,
            show_response_annotation=show_response_annotation,
            has_draws=has_posterior_draws(bundle.scenario_control.prediction),
        )

    def _plot_prior_checks(
        self,
        *,
        bundle: CoefficientResult,
        style: _PosteriorPlotStyle,
        figsize: tuple[float, float] | None,
    ) -> tuple[plt.Figure, plt.Axes]:
        """Render the reduced prior-check panel set.

        Prior-implied bands are typically far wider than the data, so the
        counterfactual decomposition and causal-impact annotation are dropped
        rather than autoscaled into uselessness. The question a prior check
        answers is whether the prior-implied group predictions are plausible
        against the observed series — one panel suffices.
        """
        fig, ax = plt.subplots(figsize=figsize)

        # Plot raw data
        sns.scatterplot(
            self.data,
            x=self.time_variable_name,
            y=self.outcome_variable_name,
            hue=self.group_variable_name,
            alpha=1,
            legend=False,
            markers=True,
            ax=ax,
        )

        # Plot prior-implied model fit to control group
        h_line, h_patch = plot_posterior_over_x(
            bundle.scenario_control.inputs[self.time_variable_name].values,
            bundle.scenario_control.prediction.isel(treated_units=0),
            ax=ax,
            **style,
            plot_hdi_kwargs={"color": "C0"},
            label="Control group",
        )
        handles = [tuple(h_line) if isinstance(h_line, list) else (h_line, h_patch)]
        labels = ["Control group"]

        # Plot prior-implied model fit to treatment group
        h_line, h_patch = plot_posterior_over_x(
            bundle.scenario_treated.inputs[self.time_variable_name].values,
            bundle.scenario_treated.prediction.isel(treated_units=0),
            ax=ax,
            **style,
            plot_hdi_kwargs={"color": "C1"},
            label="Treatment group",
        )
        handles.append(tuple(h_line) if isinstance(h_line, list) else (h_line, h_patch))
        labels.append("Treatment group")

        ax.legend(
            handles=(h_tuple for h_tuple in handles),
            labels=labels,
            fontsize=LEGEND_FONT_SIZE,
        )
        ax.set(title="Prior predictive check")
        return fig, ax

    def effect_summary(
        self,
        *,
        group: Literal["prior", "posterior"] = "posterior",
        direction: Literal["increase", "decrease", "two-sided"] = "increase",
        alpha: float = 0.05,
        min_effect: float | None = None,
    ) -> EffectSummary:
        """
        Generate a decision-ready summary of causal effects for Difference-in-Differences.

        Parameters
        ----------
        group : {"prior", "posterior"}, default "posterior"
            Which draw group to summarize. ``"prior"`` requires
            :meth:`sample_prior_predictive` and produces prior-appropriate
            prose — under a neutral prior, ``P(effect > 0)`` should sit near
            0.5, so a tail probability far from 0.5 flags a design-matrix or
            prior-specification problem rather than a causal finding.
            ``"posterior"`` requires :meth:`fit`.
        direction : {"increase", "decrease", "two-sided"}, default="increase"
            Direction for tail probability calculation (ignored for
            point-estimate predictions).
        alpha : float, default=0.05
            Significance level for HDI/CI intervals (1-alpha confidence level).
        min_effect : float, optional
            Region of Practical Equivalence (ROPE) threshold (ignored for
            point-estimate predictions).

        Returns
        -------
        ~causalpy.reporting.EffectSummary
            Object with .table (DataFrame) and .text (str) attributes

        Raises
        ------
        ValueError
            If the OLS design matrix is rank deficient or the fit has no residual degrees of freedom.
        """
        bundle = self._require_bundle(group)
        if self._model_backend.is_bayesian:
            return _effect_summary_did(
                bundle,
                direction=direction,
                alpha=alpha,
                min_effect=min_effect,
                group=group,
            )
        else:
            # OLS DiD
            stats = _compute_statistics_did_ols(self, alpha=alpha)
            table = _generate_table_did_ols(stats)
            text = _generate_prose_did_ols(stats, alpha=alpha)
            return EffectSummary(table=table, text=text)
