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
"""Custom PyMC models for causal inference."""

import inspect
import warnings
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from copy import deepcopy
from typing import Any, Literal

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
import pytensor
import pytensor.tensor as pt
import xarray as xr
from patsy import dmatrix
from pymc_extras.prior import Prior

from causalpy.custom_exceptions import GroupNotSampledException
from causalpy.utils import _bayesian_r2_score, _design_fingerprint
from causalpy.variable_selection_priors import VariableSelectionPrior


def _as_xtensor_obs_ind(x: Any) -> Any:
    """Convert a tensor-like input to an obs_ind xtensor."""
    import pytensor.xtensor as ptx

    return ptx.as_xtensor(x, dims=("obs_ind",))


def _uses_xtensor_api(function: Any) -> bool:
    """Return True when an upstream transform expects xtensor inputs."""
    try:
        return "as_xtensor" in inspect.getsource(function)
    except (OSError, TypeError):
        code = getattr(function, "__code__", None)
        return code is not None and "as_xtensor" in code.co_names


def _call_time_component_apply(
    component: Any,
    t: Any,
) -> Any:
    """Call time components across tensor and xtensor variants."""
    parameters = inspect.signature(component.apply).parameters
    if _uses_xtensor_api(component.apply) or (
        "sum" in parameters and "result_callback" not in parameters
    ):
        t = _as_xtensor_obs_ind(t)
    result = component.apply(t)
    return getattr(result, "values", result)


def _call_seasonality_component_apply(
    seasonality_component: Any,
    dayofperiod: Any,
) -> Any:
    """Call seasonality components across tensor and xtensor variants."""
    return _call_time_component_apply(seasonality_component, dayofperiod)


def _extend_datatree_left(idata: xr.DataTree, other: xr.DataTree) -> xr.DataTree:
    """Add DataTree groups without replacing groups already in ``idata``."""
    for group, node in other.children.items():
        if group not in idata:
            idata[group] = node
    return idata


def _assign_group_coords(idata: xr.DataTree, group: str, **coords: Any) -> xr.DataTree:
    """Assign coordinates to a DataTree group through its Dataset."""
    idata[group] = idata[group].to_dataset().assign_coords(**coords)
    return idata


class PyMCModel(pm.Model):
    """A wrapper class for PyMC models. This provides a scikit-learn like interface with
    methods like `fit`, `predict`, and `score`. It also provides other methods which are
    useful for causal inference.

    The base :meth:`_data_setter` assumes the model graph contains mutable data
    nodes named ``"X"`` (predictors) and ``"y"`` (target).  Subclasses that use
    different data nodes should override :meth:`_data_setter`.  See
    :class:`BayesianBasisExpansionTimeSeries` for an example.

    Parameters
    ----------
    sample_kwargs : dict, optional
        Dictionary of kwargs that get unpacked and passed to the
        :func:`pymc.sample` function. Defaults to an empty dictionary if
        ``None``.
    priors : dict, optional
        Dictionary of priors for the model. Defaults to ``None``, in which
        case default priors are used.
    prior_sample_kwargs : dict, optional
        Dictionary of kwargs that get unpacked and passed to the
        :func:`pymc.sample_prior_predictive` function when the prior
        predictive phase runs. Defaults to ``{"draws": 500}`` plus the
        posterior ``random_seed`` if ``None``.

    Examples
    --------
    >>> import causalpy as cp
    >>> import numpy as np
    >>> import pymc as pm
    >>> from causalpy.pymc_models import PyMCModel
    >>> class MyToyModel(PyMCModel):
    ...     def build_model(self, X, y, coords):
    ...         with self:
    ...             self.add_coords(coords)
    ...             X_ = pm.Data(name="X", value=X)
    ...             y_ = pm.Data(name="y", value=y)
    ...             beta = pm.Normal(
    ...                 "beta", mu=0, sigma=1, shape=(y.shape[1], X.shape[1])
    ...             )
    ...             sigma = pm.HalfNormal("sigma", sigma=1, shape=y.shape[1])
    ...             mu = pm.Deterministic(
    ...                 "mu", pm.math.dot(X_, beta.T), dims=["obs_ind", "treated_units"]
    ...             )
    ...             pm.Normal("y_hat", mu=mu, sigma=sigma, observed=y_)
    >>> rng = np.random.default_rng(seed=42)
    >>> X = xr.DataArray(
    ...     rng.normal(loc=0, scale=1, size=(20, 2)),
    ...     dims=["obs_ind", "coeffs"],
    ...     coords={"obs_ind": np.arange(20), "coeffs": ["coeff_0", "coeff_1"]},
    ... )
    >>> y = xr.DataArray(
    ...     rng.normal(loc=0, scale=1, size=(20, 1)),
    ...     dims=["obs_ind", "treated_units"],
    ...     coords={"obs_ind": np.arange(20), "treated_units": ["unit_0"]},
    ... )
    >>> model = MyToyModel(
    ...     sample_kwargs={
    ...         "chains": 2,
    ...         "draws": 2000,
    ...         "progressbar": False,
    ...         "random_seed": 42,
    ...     }
    ... )
    >>> _ = model.fit(
    ...     X,
    ...     y,
    ...     coords={
    ...         "coeffs": ["coeff_0", "coeff_1"],
    ...         "obs_ind": np.arange(20),
    ...         "treated_units": ["unit_0"],
    ...     },
    ... )
    >>> model.score(X, y)  # doctest: +ELLIPSIS
    unit_0_r2        ...
    unit_0_r2_std    ...
    dtype: float64
    >>> X_new = rng.normal(loc=0, scale=1, size=(20, 2))
    >>> _ = model.predict(X_new)
    """

    default_priors: dict[str, Prior] = {}

    #: Whether this backend can sample a prior predictive phase. Backends
    #: without one raise ``PriorPredictiveNotSupportedException`` from
    #: :meth:`sample_prior_predictive`.
    supports_prior_predictive: bool = True

    def priors_from_data(self, X, y) -> dict[str, Any]:
        """
        Generate priors dynamically based on the input data.

        This method allows models to set sensible priors that adapt to the scale
        and characteristics of the actual data being analyzed. It's called during
        the `fit()` method before model building, allowing data-driven prior
        specification that can improve model performance and convergence.

        The priors returned by this method are merged with any user-specified
        priors (passed via the `priors` parameter in `__init__`), with
        user-specified priors taking precedence in case of conflicts.

        Parameters
        ----------
        X : xarray.DataArray
            Input features/covariates with dimensions ["obs_ind", "coeffs"].
            Used to understand the scale and structure of predictors.
        y : xarray.DataArray
            Target variable with dimensions ["obs_ind", "treated_units"].
            Used to understand the scale and structure of the outcome.

        Returns
        -------
        Dict[str, Prior]
            Dictionary mapping parameter names to Prior objects. The keys should
            match parameter names used in the model's `build_model()` method.

        See Also
        --------
        WeightedSumFitter.priors_from_data : Example implementation that sets
            Dirichlet prior shape based on number of control units.

        Notes
        -----
        The base implementation returns an empty dictionary, meaning no
        data-driven priors are set by default. Subclasses should override
        this method to implement data-adaptive prior specification.

        **Priority Order for Priors:**
        1. User-specified priors (passed to `__init__`)
        2. Data-driven priors (from this method)
        3. Default priors (from `default_priors` property)

        Examples
        --------
        A typical implementation might scale priors based on data variance:

        >>> def priors_from_data(self, X, y):
        ...     y_std = float(y.std())
        ...     return {
        ...         "sigma": Prior("HalfNormal", sigma=y_std, dims="treated_units"),
        ...         "beta": Prior(
        ...             "Normal",
        ...             mu=0,
        ...             sigma=2 * y_std,
        ...             dims=["treated_units", "coeffs"],
        ...         ),
        ...     }

        Or set shape parameters based on data dimensions:

        >>> def priors_from_data(self, X, y):
        ...     n_predictors = X.shape[1]
        ...     return {
        ...         "beta": Prior(
        ...             "Dirichlet",
        ...             a=np.ones(n_predictors),
        ...             dims=["treated_units", "coeffs"],
        ...         )
        ...     }
        """
        return {}

    def __init__(
        self,
        sample_kwargs: dict[str, Any] | None = None,
        priors: dict[str, Any] | None = None,
        prior_sample_kwargs: dict[str, Any] | None = None,
    ) -> None:
        """
        Parameters
        ----------
        sample_kwargs : dict, optional
            Dictionary of kwargs that get unpacked and passed to the
            :func:`pymc.sample` function. Defaults to an empty dictionary
            if None.
        priors : dict, optional
            Dictionary of priors for the model. Defaults to None, in which
            case default priors are used.
        prior_sample_kwargs : dict, optional
            Dictionary of kwargs that get unpacked and passed to the
            :func:`pymc.sample_prior_predictive` function when the prior
            predictive phase runs. Defaults to ``{"draws": 500}`` plus the
            posterior ``random_seed`` if ``None``.
        """
        super().__init__()

        self.idata: xr.DataTree | None = None
        self.sample_kwargs = sample_kwargs if sample_kwargs is not None else {}
        self.prior_sample_kwargs = (
            prior_sample_kwargs
            if prior_sample_kwargs is not None
            else {
                "draws": 500,
                "random_seed": self.sample_kwargs.get("random_seed"),
            }
        )
        self._user_priors = priors

        self.priors = {**self.default_priors, **(priors or {})}
        #: Whether the PyMC graph has been constructed. A graph is built at
        #: most once per instance; re-sampling never rebuilds it.
        self._built = False
        #: Fingerprint of the inputs the graph was built with, so a second
        #: ``build()`` with different data fails loudly instead of being
        #: silently ignored.
        self._built_input_fingerprint: tuple | None = None

    def _clone(self, priors: dict[str, Any] | None = None) -> "PyMCModel":
        """Create a fresh, unfitted copy with the same configuration.

        ``copy.deepcopy`` of a ``pm.Model`` subclass loses its class
        identity, so this method constructs a new instance from the
        stored init parameters instead.

        ``priors`` overrides the stored user priors on the copy. It is the sole
        supported way to re-instantiate a model with a different prior set (used
        by the ``auto_scale_sigma=False`` opt-out to pin the legacy noise prior),
        so that no ``type(model)(...)`` reconstruction that could silently drop
        subclass ``__init__`` configuration exists outside ``_clone``. Omitting
        it (the ``clone_model`` sensitivity-check path) preserves the stored
        priors unchanged.
        """
        return type(self)(
            sample_kwargs=dict(self.sample_kwargs),
            prior_sample_kwargs=dict(self.prior_sample_kwargs),
            priors=self._user_priors if priors is None else priors,
        )

    def build_model(
        self,
        X: xr.DataArray | dict[str, xr.DataArray],
        y: xr.DataArray | dict[str, xr.DataArray],
        coords: dict[str, Any] | None,
    ) -> None:
        """Construct the PyMC model graph.

        Subclasses must override this method to declare priors, deterministic
        nodes, and the likelihood for the model.

        Parameters
        ----------
        X : xarray.DataArray or dict of str to xarray.DataArray
            Input features, or component inputs for specialized mapping models.
        y : xarray.DataArray or dict of str to xarray.DataArray
            Target values, or component targets for specialized mapping models.
        coords : dict or None
            Mapping of named dimensions to coordinate labels for the
            underlying ``pm.Model``.

        Raises
        ------
        NotImplementedError
            Always, when called on the base class.
        """
        raise NotImplementedError(
            "This method must be implemented by a subclass"
        )  # pragma: no cover

    def _data_setter(self, X: xr.DataArray) -> None:
        """
        Set data for the model for prediction.

        This method is called by :meth:`predict` to register new predictor data
        and reshape the target placeholder so that ``pm.sample_posterior_predictive``
        can run with the new observation count.

        The base implementation updates mutable data nodes named ``"X"`` and
        ``"y"``.  Subclasses that use different data nodes should override this
        method.  See :class:`BayesianBasisExpansionTimeSeries` for an example.
        """
        for name in ("X", "y"):
            if name not in self.named_vars:
                raise ValueError(
                    f"Data node '{name}' not found in model. "
                    f"If your model uses different data node names, "
                    f"override _data_setter() (see "
                    f"BayesianBasisExpansionTimeSeries for an example)."
                )

        new_no_of_observations = X.shape[0]

        # Use integer indices for obs_ind to avoid datetime compatibility issues with PyMC
        obs_coords = np.arange(new_no_of_observations)

        with self:
            treated_units_coord = getattr(self, "coords", {}).get("treated_units")
            if treated_units_coord is None:
                n_treated_units = getattr(self, "_n_treated_units", 1)
            else:
                n_treated_units = len(treated_units_coord)

            pm.set_data(
                {"X": X, "y": np.zeros((new_no_of_observations, n_treated_units))},
                coords={"obs_ind": obs_coords},
            )

    def build(
        self,
        X: xr.DataArray | dict[str, xr.DataArray],
        y: xr.DataArray | dict[str, xr.DataArray],
        coords: dict[str, Any] | None = None,
    ) -> None:
        """Construct the PyMC graph without sampling anything.

        Merges the effective prior set (defaults -> data-derived -> user) and
        calls :meth:`build_model`. Idempotent by skipping when the graph
        already exists: a graph is built at most once per instance, so this is
        safe to call before every sampling verb.

        Parameters
        ----------
        X : xarray.DataArray or dict of str to xarray.DataArray
            Input features as a labeled array, or mapping inputs for models
            that accept them.
        y : xarray.DataArray or dict of str to xarray.DataArray
            Target values as a labeled array, or mapping inputs for models
            that accept them.
        coords : dict, optional
            Dictionary with coordinate names for named dimensions.
        """
        if self._built:
            if _design_fingerprint(X, y) != self._built_input_fingerprint:
                raise RuntimeError(
                    "This model is already built with different inputs. The "
                    "PyMC graph is built exactly once per instance; assign a "
                    "fresh model instance instead of rebuilding."
                )
            return
        mapping_inputs = isinstance(X, dict) and isinstance(y, dict)
        coordinate_arrays: Iterable[xr.DataArray]
        if isinstance(X, dict) and isinstance(y, dict):
            valid_mapping = all(
                isinstance(value, xr.DataArray)
                for data in (X, y)
                for value in data.values()
            )
            if not (X and y and valid_mapping):
                raise TypeError(
                    "Mapping inputs must be non-empty dictionaries mapping "
                    "strings to xarray.DataArray objects"
                )
            coordinate_arrays = X.values()
        elif not isinstance(X, xr.DataArray) or not isinstance(y, xr.DataArray):
            raise TypeError(
                "X and y must both be xarray.DataArray objects (or both be "
                "mappings); specialized mapping inputs must be built through "
                "PyMCModelAdapter"
            )
        else:
            coordinate_arrays = (X, y)
            self._n_treated_units = y.sizes.get("treated_units", 1)

        coords = {} if coords is None else coords.copy()
        for data in coordinate_arrays:
            for dimension in data.dims:
                coords.setdefault(str(dimension), data.get_index(dimension))

        # Merge the effective priors from scratch, exactly once per graph.
        # Precedence is defaults -> data-derived -> user.
        self.priors = {
            **self.default_priors,
            **self.priors_from_data(X, y),
            **(self._user_priors or {}),
        }
        self.build_model(X, y, coords)
        # Recorded so sample_posterior() can re-arm the graph's mutable data
        # nodes after any forward-sampling call re-purposed them (predict()
        # permanently points data nodes at whatever array it conditioned on).
        # Subclasses whose graphs use different node names override build()
        # and populate this mapping themselves.
        self._build_data_nodes: dict[str, np.ndarray] = (
            {} if mapping_inputs else {"X": np.asarray(X), "y": np.asarray(y)}
        )
        self._built_input_fingerprint = _design_fingerprint(X, y)
        self._built = True

    def _rearm_fit_data(self) -> None:
        """Point the graph's data nodes back at their build-time arrays.

        Forward sampling via :meth:`predict` mutates those nodes to the
        conditioning array's shape; posterior sampling must always see the
        design the graph was built with. Models without recorded data nodes
        (mapping-input builds, fused-fit overrides) skip silently.
        """
        payload = {
            name: value
            for name, value in getattr(self, "_build_data_nodes", {}).items()
            if name in self.named_vars
        }
        if not payload:
            return
        n_obs = next(iter(payload.values())).shape[0]
        with self:
            pm.set_data(
                payload,
                coords={"obs_ind": np.arange(n_obs)},
            )

    def require_built(self) -> None:
        """Raise unless the PyMC graph has been constructed with :meth:`build`."""
        if not self._built:
            raise RuntimeError(
                "Model graph has not been built. Call build(X, y, coords) — "
                "or an experiment's build() / fit() / sample_prior_predictive(), "
                "which auto-call it — before sampling."
            )

    def sample_prior_predictive(self, **kwargs: Any) -> xr.DataTree:
        """Sample the prior predictive phase and merge it into ``idata``.

        Other Parameters
        ----------------
        **kwargs
            Keyword arguments override ``prior_sample_kwargs`` for this call only.

        Notes
        -----
        Re-sampling overwrites the previous ``prior`` / ``prior_predictive``
        groups without touching any other group.
        """
        self.require_built()
        self._rearm_fit_data()
        resolved = {**self.prior_sample_kwargs, **kwargs}
        with self:
            prior_idata = pm.sample_prior_predictive(**resolved)
        if self.idata is None:
            self.idata = prior_idata
        else:
            for group in ("prior", "prior_predictive"):
                self.idata[group] = prior_idata[group]
        return self.idata

    def _ppc_var_names(self) -> list[str] | None:
        """Variable subset drawn by posterior-predictive sampling.

        ``None`` samples every observed random variable. Subclasses with
        large graphs may restrict the draw set; see
        :class:`~causalpy.pymc_models.BayesianBasisExpansionTimeSeries`.
        """
        return None

    def _ppc_progressbar(self) -> bool:
        """Progressbar setting for posterior-predictive sampling."""
        return False

    def sample_posterior(self, **kwargs: Any) -> xr.DataTree:
        """Sample the posterior phase: NUTS plus posterior predictive draws.

        Other Parameters
        ----------------
        **kwargs
            Keyword arguments override ``sample_kwargs`` for this call only.

        Notes
        -----
        Re-sampling overwrites the ``posterior`` / ``sample_stats`` /
        ``posterior_predictive`` groups and leaves every other group — in
        particular a previously sampled prior phase — untouched.
        """
        self.require_built()
        self._rearm_fit_data()
        resolved = {**self.sample_kwargs, **kwargs}
        random_seed = resolved.get("random_seed")
        with self:
            post = pm.sample(**resolved)
            if post is None:
                raise RuntimeError("pm.sample() returned None")
            if self.idata is None:
                self.idata = post
            else:
                self.idata["posterior"] = post["posterior"]
                if "sample_stats" in post.children:
                    self.idata["sample_stats"] = post["sample_stats"]
            predictive = pm.sample_posterior_predictive(
                self.idata,
                var_names=self._ppc_var_names(),
                progressbar=self._ppc_progressbar(),
                random_seed=random_seed,
                extend_inferencedata=False,
            )
            self.idata["posterior_predictive"] = predictive["posterior_predictive"]
        return self.idata

    def fit(
        self,
        X: xr.DataArray | dict[str, xr.DataArray],
        y: xr.DataArray | dict[str, xr.DataArray],
        coords: dict[str, Any] | None = None,
    ) -> xr.DataTree:
        """Build the graph (if needed), then sample prior and posterior phases.

        The prior phase runs first so that a prior-sampling failure surfaces
        before compute is spent on MCMC. This is the eager convenience entry
        point for direct model users; experiments drive the phases separately
        through their own lazy lifecycle.

        Parameters
        ----------
        X : xarray.DataArray or dict of str to xarray.DataArray
            Input features as a labeled array, or mapping inputs.
        y : xarray.DataArray or dict of str to xarray.DataArray
            Target values as a labeled array, or mapping inputs.
        coords : dict, optional
            Dictionary with coordinate names for named dimensions.
            Defaults to None.

        Returns
        -------
        :class:`xarray.DataTree`
            DataTree containing the samples.
        """
        self.build(X=X, y=y, coords=coords)
        self.sample_prior_predictive()
        return self.sample_posterior()

    def build_mapping(
        self,
        X: dict[str, xr.DataArray],
        y: dict[str, xr.DataArray],
        coords: dict[str, Any] | None = None,
    ) -> None:
        """Construct a specialized mapping-input graph without sampling.

        Like :meth:`fit_mapping`, this hook requires an explicit subclass
        implementation. Mapping models should validate their components and
        delegate graph construction to :meth:`build`, without running their
        eager ``fit_mapping`` implementation.

        Parameters
        ----------
        X : dict of str to xarray.DataArray
            Labeled predictor arrays for specialized model components.
        y : dict of str to xarray.DataArray
            Labeled target arrays for specialized model components.
        coords : dict, optional
            Coordinate metadata for the model.
        """
        raise TypeError(f"{type(self).__name__} does not support mapping-valued inputs")

    def fit_mapping(
        self,
        X: dict[str, xr.DataArray],
        y: dict[str, xr.DataArray],
        coords: dict[str, Any] | None = None,
    ) -> xr.DataTree:
        """Fit a specialized model that accepts mapping-valued inputs.

        Parameters
        ----------
        X : dict of str to xarray.DataArray
            Labeled predictor arrays for specialized model components.
        y : dict of str to xarray.DataArray
            Labeled target arrays for specialized model components.
        coords : dict, optional
            Coordinate metadata for the model.
        """
        raise TypeError(f"{type(self).__name__} does not support mapping-valued inputs")

    def require_group(self, group: Literal["prior", "posterior"]) -> xr.Dataset:
        """Return the draws Dataset for *group* or raise an actionable error.

        Parameters
        ----------
        group : {"prior", "posterior"}
            Requested draw group.

        Returns
        -------
        :class:`xarray.Dataset`
            The conditioning draws for *group*.
        """
        if group not in ("prior", "posterior"):
            raise ValueError(f"group must be 'prior' or 'posterior', got {group!r}")
        if self.idata is None or group not in self.idata.children:
            call = "fit()" if group == "posterior" else "sample_prior_predictive()"
            raise GroupNotSampledException(
                f"No {group!r} draws are available on this model. Call {call} first.",
                group=group,
            )
        return self.idata.children[group].to_dataset()

    def predict(
        self,
        X: xr.DataArray,
        coords: dict[str, Any] | None = None,
        out_of_sample: bool | None = False,
        *,
        group: Literal["prior", "posterior"] = "posterior",
    ) -> xr.DataTree:
        """
        Predict data given input data `X`, conditioned on the given draw group.

        .. caution::
            Results in KeyError if model hasn't been fit.

        Parameters
        ----------
        X : xarray.DataArray
            Input features for which predictions are required.
        coords : dict, optional
            Coordinate names for named dimensions. Forwarded to subclass
            ``_data_setter`` overrides; ignored by the base implementation.
        out_of_sample : bool, optional
            Marker for out-of-sample prediction. Reserved for subclasses;
            the base implementation does not act on it.
        group : {"prior", "posterior"}, default "posterior"
            Draw group to condition forward sampling on. ``"prior"``
            reproduces the posterior-predictive machinery using prior draws,
            which is how the experiment-level prior phase computes
            counterfactuals without any posterior.

        Returns
        -------
        :class:`xarray.DataTree`
            Forward samples in the ``posterior_predictive`` group (PyMC's
            canonical output location regardless of conditioning group) on
            dims ``("chain", "draw", "obs_ind", "treated_units")``.
        """
        conditioning_draws = self.require_group(group)
        random_seed = self.sample_kwargs.get("random_seed", None)
        # NOTE: _data_setter permanently re-arms the graph's mutable data to
        # *X*. Downstream posterior sampling must go through
        # :meth:`sample_posterior`, which re-arms the build-time arrays first;
        # this mirrors the historical eager flow, where predictions only ever
        # followed all sampling.
        # Base _data_setter doesn't use coords, but subclasses might override _data_setter to use it.
        # If a subclass needs coords in _data_setter, it should handle it.
        self._data_setter(X)
        with self:
            pp = pm.sample_posterior_predictive(
                conditioning_draws,
                var_names=["y_hat", "mu"],
                progressbar=False,
                random_seed=random_seed,
            )

        # Assign coordinates from input X because PyMC uses integer indices internally while experiments need original coordinates (e.g., datetimes) for canonical observed-minus-``mu`` impact.
        if isinstance(X, xr.DataArray) and "obs_ind" in X.coords:
            _assign_group_coords(pp, "posterior_predictive", obs_ind=X.obs_ind)

        return pp

    def score(self, X, y, coords: dict[str, Any] | None = None) -> pd.Series:
        """Score the Bayesian :math:`R^2` given inputs ``X`` and outputs ``y``.

        Note that the score is based on a comparison of the observed data ``y`` and the
        model's expected value of the data, `mu`.

        .. caution::

            The Bayesian :math:`R^2` is not the same as the traditional coefficient of
            determination, https://en.wikipedia.org/wiki/Coefficient_of_determination.

        Parameters
        ----------
        X : xarray.DataArray
            Input features.
        y : xarray.DataArray
            Observed targets to score against the posterior predictive mean.
        coords : dict, optional
            Coordinate names for named dimensions. Forwarded to
            :meth:`predict`; ignored by the base implementation.
        """
        pp = self.predict(X)
        mu_data = az.extract(pp, group="posterior_predictive", var_names="mu")
        return _unit_r2_scores(mu_data, y)

    def score_from_prediction(self, mu: xr.DataArray, y: xr.DataArray) -> pd.Series:
        """Compute the Bayesian :math:`R^2` from already-sampled ``mu`` draws.

        Reuses a prediction that has already been drawn (e.g. the canonical
        container returned by the model adapter's ``predict()``) instead of
        resampling the posterior predictive distribution, which :meth:`score`
        would otherwise trigger internally.

        Parameters
        ----------
        mu : xr.DataArray
            Posterior draws of ``mu`` with ``chain``, ``draw``, ``obs_ind`` and
            ``treated_units`` dimensions.
        y : xr.DataArray
            Observed targets to score against the posterior predictive mean.
        """
        return _unit_r2_scores(mu.stack(sample=("chain", "draw")), y)


def _unit_r2_scores(mu_data: xr.DataArray, y: xr.DataArray) -> pd.Series:
    """Per-treated-unit Bayesian :math:`R^2` from ``mu`` draws stacked on ``sample``."""
    scores = {}

    # Always iterate over treated_units dimension - no branching needed!
    for i, unit in enumerate(mu_data.coords["treated_units"].values):
        unit_mu = mu_data.sel(treated_units=unit).transpose("sample", "obs_ind")
        unit_y = y.sel(treated_units=unit).data
        unit_score = _bayesian_r2_score(unit_y, unit_mu.data)
        scores[f"unit_{i}_r2"] = unit_score["r2"]
        scores[f"unit_{i}_r2_std"] = unit_score["r2_std"]

    return pd.Series(scores)


class LinearRegression(PyMCModel):
    r"""
    Custom PyMC model for linear regression.

    Defines the PyMC model

    .. math::
        \beta &\sim \mathrm{Normal}(0, 50) \\
        \sigma &\sim \mathrm{HalfNormal}(1) \\
        \mu &= X \cdot \beta \\
        y &\sim \mathrm{Normal}(\mu, \sigma) \\

    Examples
    --------
    >>> import causalpy as cp
    >>> import numpy as np
    >>> import xarray as xr
    >>> from causalpy.pymc_models import LinearRegression
    >>> rd = cp.load_data("rd")
    >>> rd["treated"] = rd["treated"].astype(int)
    >>> coeffs = ["x", "treated"]
    >>> X = xr.DataArray(
    ...     rd[coeffs].values,
    ...     dims=["obs_ind", "coeffs"],
    ...     coords={"obs_ind": rd.index, "coeffs": coeffs},
    ... )
    >>> y = xr.DataArray(
    ...     rd["y"].values[:, None],
    ...     dims=["obs_ind", "treated_units"],
    ...     coords={"obs_ind": rd.index, "treated_units": ["unit_0"]},
    ... )
    >>> lr = LinearRegression(sample_kwargs={"progressbar": False})
    >>> coords={"coeffs": coeffs, "obs_ind": np.arange(rd.shape[0]), "treated_units": ["unit_0"]}
    >>> _ = lr.fit(X, y, coords=coords)
    """  # noqa: W605

    default_priors = {
        "beta": Prior("Normal", mu=0, sigma=50, dims=["treated_units", "coeffs"]),
        "y_hat": Prior(
            "Normal",
            sigma=Prior("HalfNormal", sigma=1, dims=["treated_units"]),
            dims=["obs_ind", "treated_units"],
        ),
    }

    def build_model(
        self,
        X: xr.DataArray | dict[str, xr.DataArray],
        y: xr.DataArray | dict[str, xr.DataArray],
        coords: dict[str, Any] | None,
    ) -> None:
        """
        Define the PyMC model.

        Parameters
        ----------
        X : xarray.DataArray
            Design matrix with dims ``("obs_ind", "coeffs")``.
        y : xarray.DataArray
            Outcome with dims ``("obs_ind", "treated_units")``.
        coords : dict or None
            Coordinate names for the model's named dimensions.
        """
        with self:
            # Ensure treated_units coordinate exists for consistency
            if coords is not None and "treated_units" not in coords:
                coords = coords.copy()
                coords["treated_units"] = ["unit_0"]

            self.add_coords(coords)
            X = pm.Data("X", X, dims=["obs_ind", "coeffs"])
            y = pm.Data("y", y, dims=["obs_ind", "treated_units"])
            beta = self.priors["beta"].create_variable("beta")
            mu = pm.Deterministic(
                "mu", pt.dot(X, beta.T), dims=["obs_ind", "treated_units"]
            )
            self.priors["y_hat"].create_likelihood_variable("y_hat", mu=mu, observed=y)


#: The observation-noise prior both weighted-sum fitters carried before #887 made
#: the scale data-derived. It stays their declared default (so a fit that never
#: reaches ``priors_from_data`` is unchanged) and doubles as the opt-out prior.
_LEGACY_Y_HAT_PRIOR = Prior(
    "Normal",
    sigma=Prior("HalfNormal", sigma=1, dims=["treated_units"]),
    dims=["obs_ind", "treated_units"],
)


def _uses_stock_y_hat_default(model: "PyMCModel") -> bool:
    """Report whether a model still declares the stock ``y_hat`` default prior.

    Automatic scaling replaces a default the user never chose. A subclass that
    declares its own ``y_hat`` default *has* chosen one, so it is left alone;
    subclasses that only customise other parts of the model are still scaled.

    Parameters
    ----------
    model : PyMCModel
        Model whose declared default priors are inspected.

    Returns
    -------
    bool
        ``True`` when the ``y_hat`` default is ``_LEGACY_Y_HAT_PRIOR``.
    """
    return type(model).default_priors.get("y_hat") is _LEGACY_Y_HAT_PRIOR


#: Fallback outcome scale used when a treated unit's pre-treatment spread cannot
#: be estimated (a constant or sub-resolution series, or fewer than two
#: observations). Keeping the scale at 1 reproduces the legacy ``HalfNormal(1)``
#: order of magnitude for those degenerate units instead of failing a fit that
#: used to work.
_DEGENERATE_OUTCOME_SCALE = 1.0


def _data_scaled_y_hat_prior(y: xr.DataArray) -> Prior:
    """Build a per-treated-unit observation-noise prior from outcome scale.

    Each treated unit's rate is ``2 / s_i``, giving ``sigma_i`` a prior mean of
    ``s_i / 2``, where ``s_i`` is that unit's sample standard deviation. Units
    whose spread is not estimable -- constant, varying only below the outcome's
    floating-point resolution, or with fewer than two observations -- fall back
    to ``s_i = 1`` with a warning; non-finite outcomes are a data error and are
    rejected.
    """
    y_values = np.asarray(
        y.transpose("obs_ind", "treated_units").values,
        dtype=float,
    )
    treated_units = np.asarray(y.get_index("treated_units"))
    non_finite = ~np.isfinite(y_values).all(axis=0)
    if np.any(non_finite):
        raise ValueError(
            "Cannot data-scale the y_hat observation-noise prior: the fitted "
            "outcome contains non-finite values for treated unit(s) "
            f"{_format_treated_units(treated_units[non_finite])}. Clean the data, "
            "or pass a custom y_hat prior; SyntheticControl callers can "
            "alternatively use auto_scale_sigma=False to retain HalfNormal(1)."
        )
    if y_values.shape[0] < 2:
        scales = np.zeros(y_values.shape[1])
        magnitudes = np.zeros(y_values.shape[1])
    else:
        scales = np.std(y_values, axis=0, ddof=1)
        magnitudes = np.max(np.abs(y_values), axis=0)
    with np.errstate(divide="ignore", over="ignore"):
        rates = 2 / scales
    # A spread carries no usable scale information in two cases. First, when it
    # is zero or subnormal, ``2 / s`` overflows to non-finite or is non-positive.
    # Second -- and this is the case the plain finite/positive test above misses
    # -- when it is finite but negligible *relative to the outcome's own
    # magnitude*. ``eps * |y|`` is the width of one representable float64 step at
    # that magnitude, so a spread at or below it is indistinguishable from
    # rounding noise; ``2 / s`` would mint that noise into an absurdly tight yet
    # finite prior (a near-constant series -- e.g. a broken data pull -- is
    # exactly this). The threshold is deliberately the resolution floor and no
    # larger: above it the spread is genuine signal, however small in absolute
    # terms, and the scale-equivariant ``Exponential(2 / s)`` prior is already
    # calibrated to it. Both degenerate cases fall back to the default scale.
    resolution = np.finfo(y_values.dtype).eps * magnitudes
    degenerate = ~np.isfinite(rates) | (rates <= 0) | (scales <= resolution)
    if np.any(degenerate):
        warnings.warn(
            "Cannot estimate the pre-treatment outcome scale for treated unit(s) "
            f"{_format_treated_units(treated_units[degenerate])}; the series is "
            "constant, varies only below its floating-point resolution, or has "
            "fewer than two observations. Falling back to an observation-noise "
            f"scale of {_DEGENERATE_OUTCOME_SCALE} for those units. Pass a custom "
            "y_hat prior to control this explicitly.",
            UserWarning,
            stacklevel=2,
        )
        rates = np.where(degenerate, 2 / _DEGENERATE_OUTCOME_SCALE, rates)
    return Prior(
        "Normal",
        sigma=Prior("Exponential", lam=rates, dims=["treated_units"]),
        dims=["obs_ind", "treated_units"],
    )


def _graph_y_hat_prior(model: "PyMCModel") -> Prior:
    """Return the ``y_hat`` prior to build, with a data-scaled noise rate as data.

    The data-scaled default keeps each treated unit's rate as a numeric array,
    which is what ``model.priors`` reports. Built as written, those numbers
    would be literals in the PyMC graph, so every new dataset would compile its
    own PyTensor and Numba functions, a cost paid again by every refit in the
    synthetic-control planner, historical validation and power curves.
    Registering the rates as ``pm.Data`` named
    ``y_hat_sigma_rate`` keeps the graph the same for every dataset of one
    shape, so compiled functions are reused. The prior and its numbers are
    unchanged. Any other ``y_hat`` prior is returned as it is.

    Call it inside the model context.

    Parameters
    ----------
    model : PyMCModel
        Model whose effective priors are being built.

    Returns
    -------
    Prior
        The ``y_hat`` prior to create the likelihood from.
    """
    prior = model.priors["y_hat"]
    scaled = getattr(model, "_data_scaled_y_hat", None)
    if scaled is None or prior is not scaled:
        return prior
    rate = pm.Data(
        "y_hat_sigma_rate",
        np.asarray(scaled.parameters["sigma"].parameters["lam"], dtype=np.float64),
        dims="treated_units",
    )
    return Prior(
        "Normal",
        sigma=Prior("Exponential", lam=rate, dims=["treated_units"]),
        dims=scaled.dims,
    )


def _format_treated_units(units: np.ndarray) -> str:
    """Render treated-unit labels for use in diagnostics."""
    return ", ".join(repr(str(unit)) for unit in units)


class WeightedSumFitter(PyMCModel):
    r"""
    Used for synthetic control experiments.

    Defines the PyMC model. At fit time, the default observation-noise prior is
    independently scaled for each treated unit:

    .. math::
        s_i &= \operatorname{sd}(y_i) \\
        \sigma_i &\sim \operatorname{Exponential}(2 / s_i) \\
        \beta &\sim \operatorname{Dirichlet}(1,\ldots,1) \\
        \mu &= X \cdot \beta \\
        y &\sim \operatorname{Normal}(\mu, \sigma)

    The rate gives :math:`\sigma_i` a prior mean of :math:`s_i / 2`, so the
    prior says the same thing about the noise whatever units the outcome is in.
    The fixed ``HalfNormal(1)`` used before only suited outcomes on a unit-ish
    scale: on a larger outcome it pushed the posterior :math:`\sigma` far into
    its own tail, which narrows the ridge NUTS has to explore and costs both
    effective sample size and wall time. A treated unit whose pre-treatment
    series is constant has no estimable :math:`s_i`, so it falls back to
    :math:`s_i = 1` and warns.

    A custom ``y_hat`` prior, or one declared as a subclass default, takes
    precedence. ``SyntheticControl(auto_scale_sigma=False)`` keeps the legacy
    ``HalfNormal(1)`` prior.

    Examples
    --------
    >>> import causalpy as cp
    >>> import numpy as np
    >>> import xarray as xr
    >>> from causalpy.pymc_models import WeightedSumFitter
    >>> sc = cp.load_data("sc")
    >>> control_units = ['a', 'b', 'c', 'd', 'e', 'f', 'g']
    >>> X = xr.DataArray(
    ...     sc[control_units].values,
    ...     dims=["obs_ind", "coeffs"],
    ...     coords={"obs_ind": sc.index, "coeffs": control_units},
    ... )
    >>> y = xr.DataArray(
    ...     sc['actual'].values.reshape((sc.shape[0], 1)),
    ...     dims=["obs_ind", "treated_units"],
    ...     coords={"obs_ind": sc.index, "treated_units": ["actual"]},
    ... )
    >>> coords = {
    ...     "coeffs": control_units,
    ...     "treated_units": ["actual"],
    ...     "obs_ind": np.arange(sc.shape[0]),
    ... }
    >>> wsf = WeightedSumFitter(sample_kwargs={"progressbar": False})
    >>> _ = wsf.fit(X, y, coords=coords)
    """  # noqa: W605

    default_priors = {"y_hat": _LEGACY_Y_HAT_PRIOR}

    def priors_from_data(self, X, y) -> dict[str, Any]:
        """Set data-dependent priors for weights and observation noise.

        The Dirichlet weight prior is uniform across available control units. The
        default ``y_hat`` prior uses an independent ``Exponential(lam=2 / s_i)``
        noise scale for each treated outcome, where ``s_i`` is its sample standard
        deviation. A user-provided ``y_hat`` prior, or a ``y_hat`` default
        declared by a subclass, takes precedence; so does
        ``SyntheticControl(auto_scale_sigma=False)``, which leaves the legacy
        ``HalfNormal(1)`` prior in place.

        Parameters
        ----------
        X : xarray.DataArray
            Control unit data with shape (n_obs, n_control_units).
        y : xarray.DataArray
            Treated unit outcome data.

        Returns
        -------
        dict[str, Prior]
            Data-dependent ``beta`` and, when enabled, ``y_hat`` priors.
        """
        priors = {
            "beta": Prior(
                "Dirichlet", a=np.ones(X.shape[1]), dims=["treated_units", "coeffs"]
            ),
        }
        self._data_scaled_y_hat: Prior | None = None
        if _uses_stock_y_hat_default(self) and "y_hat" not in (self._user_priors or {}):
            self._data_scaled_y_hat = _data_scaled_y_hat_prior(y)
            priors["y_hat"] = self._data_scaled_y_hat
        return priors

    def build_model(
        self,
        X: xr.DataArray | dict[str, xr.DataArray],
        y: xr.DataArray | dict[str, xr.DataArray],
        coords: dict[str, Any] | None,
    ) -> None:
        """
        Define the PyMC model.

        Parameters
        ----------
        X : xarray.DataArray
            Design matrix with dims ``("obs_ind", "coeffs")``.
        y : xarray.DataArray
            Outcome with dims ``("obs_ind", "treated_units")``.
        coords : dict or None
            Coordinate names for the model's named dimensions.
        """
        with self:
            self.add_coords(coords)
            X = pm.Data("X", X, dims=["obs_ind", "coeffs"])
            y = pm.Data("y", y, dims=["obs_ind", "treated_units"])
            beta = self.priors["beta"].create_variable("beta")
            mu = pm.Deterministic(
                "mu", pt.dot(X, beta.T), dims=["obs_ind", "treated_units"]
            )
            _graph_y_hat_prior(self).create_likelihood_variable(
                "y_hat", mu=mu, observed=y
            )


def _softmax_simplex_weights(
    name: str,
    prior: "Prior",
    n_rows: int,
    dims: list[str],
) -> "pt.TensorVariable":
    """Create simplex weights via softmax-over-Normal-logits with pinned reference.

    Pins the first logit to zero (removing softmax shift invariance), samples
    ``N - 1`` unconstrained Normal logits, and applies softmax to produce
    weights on the simplex.

    Parameters
    ----------
    name : str
        Name for the PyMC Deterministic variable (e.g., "beta", "omega").
    prior : Prior
        Prior for the raw logits. Must be a Normal prior with appropriate dims.
    n_rows : int
        Number of rows in the weight matrix (e.g., n_treated for SC, 1 for SDiD).
    dims : list[str]
        Dimension names for the output Deterministic.

    Returns
    -------
    pt.TensorVariable
        Simplex weights as a PyMC Deterministic.
    """
    if prior.distribution != "Normal":
        raise ValueError(
            f"_softmax_simplex_weights expects a Normal prior, got {prior.distribution}"
        )
    raw = prior.create_variable(f"{name}_raw")
    if n_rows == 1 and raw.ndim == 1:
        # When the prior has no "treated_units" dim (e.g. SDiD's omega_raw with
        # dims=["coeffs_raw"]), PyMC creates a 1D tensor.  Concatenate along
        # axis 0 to produce a 1D simplex of shape (N,).
        zero_logit = pt.zeros((1,))
        tilde = pt.concatenate([zero_logit, raw], axis=0)
        return pm.Deterministic(name, pt.special.softmax(tilde, axis=-1), dims=dims)
    zero_logit = pt.zeros((n_rows, 1))
    tilde = pt.concatenate([zero_logit, raw], axis=-1)
    return pm.Deterministic(name, pt.special.softmax(tilde, axis=-1), dims=dims)


class SoftmaxWeightedSumFitter(PyMCModel):
    r"""
    Weighted sum model with softmax-over-Normal-logits parameterization.

    An alternative to :class:`WeightedSumFitter` for synthetic control experiments.
    Instead of a Dirichlet prior on the simplex weights, this model places Normal
    priors on unconstrained logits and maps them to the simplex via the softmax
    transform. The first logit is pinned to zero to remove the softmax's shift
    invariance.

    Defines the PyMC model:

    .. math::
        \tilde{\beta}_1 &= 0 \\
        \tilde{\beta}_{j} &\sim \mathrm{Normal}(0, \sigma) \quad j = 2, \ldots, N \\
        \beta &= \mathrm{softmax}(\tilde{\beta}) \\
        \mu &= X \cdot \beta \\
        y &\sim \mathrm{Normal}(\mu, \sigma_y) \\

    At fit time each treated outcome gets an independent observation-noise prior
    ``Exponential(lam=2 / s_i)``, where ``s_i`` is that outcome's sample standard
    deviation, so the prior means the same thing whatever units the outcome is
    in. See :class:`WeightedSumFitter` for the rationale and the constant-series
    fallback. A custom ``y_hat`` prior, or one declared as a subclass default,
    takes precedence, and ``SyntheticControl(auto_scale_sigma=False)`` retains
    the legacy ``HalfNormal(1)`` prior.

    Notes
    -----
    The softmax-Normal parameterization and the Dirichlet prior used by
    :class:`WeightedSumFitter` both produce simplex-valued weights, but they
    encode different prior beliefs and regularization behavior:

    - **Dirichlet** (:class:`WeightedSumFitter`): With concentration ``a=1`` the
      prior is uniform on the simplex. Setting ``a < 1`` encourages sparsity
      (weights concentrating on fewer donors), while ``a > 1`` encourages
      uniformity. Regularization strength is controlled by the concentration
      parameter.

    - **Softmax-Normal** (this class): The prior scale ``sigma`` on the logits
      controls regularization. Small ``sigma`` shrinks logits toward zero,
      producing near-uniform weights (DiD-like behavior). Large ``sigma`` allows
      the data to concentrate weight on a few well-matching control units
      (SC-like behavior). The default ``sigma=1.0`` provides moderate
      regularization.

    This parameterization is motivated by the Bayesian Synthetic
    Difference-in-Differences (SDiD) formulation, where the prior scale plays
    the role of the :math:`\ell_2` regularization parameter :math:`\zeta` in the
    frequentist SDiD of Arkhangelsky et al. (2021).

    Examples
    --------
    >>> import causalpy as cp
    >>> import numpy as np
    >>> import xarray as xr
    >>> from causalpy.pymc_models import SoftmaxWeightedSumFitter
    >>> sc = cp.load_data("sc")
    >>> control_units = ['a', 'b', 'c', 'd', 'e', 'f', 'g']
    >>> X = xr.DataArray(
    ...     sc[control_units].values,
    ...     dims=["obs_ind", "coeffs"],
    ...     coords={"obs_ind": sc.index, "coeffs": control_units},
    ... )
    >>> y = xr.DataArray(
    ...     sc['actual'].values.reshape((sc.shape[0], 1)),
    ...     dims=["obs_ind", "treated_units"],
    ...     coords={"obs_ind": sc.index, "treated_units": ["actual"]},
    ... )
    >>> coords = {
    ...     "coeffs": control_units,
    ...     "treated_units": ["actual"],
    ...     "obs_ind": np.arange(sc.shape[0]),
    ... }
    >>> wsf = SoftmaxWeightedSumFitter(sample_kwargs={"progressbar": False})
    >>> _ = wsf.fit(X, y, coords=coords)
    """  # noqa: W605

    default_priors = {"y_hat": _LEGACY_Y_HAT_PRIOR}

    def priors_from_data(self, X, y) -> dict[str, Any]:
        """Set data-dependent priors for logits and observation noise.

        The Normal prior on the ``N - 1`` unconstrained logits uses
        ``sigma=1.0`` by default. The default ``y_hat`` prior uses an independent
        ``Exponential(lam=2 / s_i)`` noise scale for each treated outcome, where
        ``s_i`` is its sample standard deviation. A user-provided ``y_hat`` prior,
        or a ``y_hat`` default declared by a subclass, takes precedence; so does
        ``SyntheticControl(auto_scale_sigma=False)``, which leaves the legacy
        ``HalfNormal(1)`` prior in place.

        Unlike :meth:`WeightedSumFitter.priors_from_data`, the Normal logit prior
        broadcasts automatically via its ``dims``, so the predictor shape is not
        needed.

        Parameters
        ----------
        X : xarray.DataArray
            Control unit data with shape (n_obs, n_control_units).
        y : xarray.DataArray
            Treated unit outcome data.

        Returns
        -------
        dict[str, Prior]
            Data-dependent ``beta_raw`` and, when enabled, ``y_hat`` priors.
        """
        priors = {
            "beta_raw": Prior(
                "Normal",
                mu=0,
                sigma=1.0,
                dims=["treated_units", "coeffs_raw"],
            ),
        }
        self._data_scaled_y_hat: Prior | None = None
        if _uses_stock_y_hat_default(self) and "y_hat" not in (self._user_priors or {}):
            self._data_scaled_y_hat = _data_scaled_y_hat_prior(y)
            priors["y_hat"] = self._data_scaled_y_hat
        return priors

    def build_model(
        self,
        X: xr.DataArray | dict[str, xr.DataArray],
        y: xr.DataArray | dict[str, xr.DataArray],
        coords: dict[str, Any] | None,
    ) -> None:
        """
        Build the PyMC model with softmax-parameterized simplex weights.

        Parameters
        ----------
        X : xarray.DataArray
            Design matrix with dims ``("obs_ind", "coeffs")``.
        y : xarray.DataArray
            Outcome with dims ``("obs_ind", "treated_units")``.
        coords : dict or None
            Coordinate names for the model's named dimensions.
        """
        if not coords or "coeffs" not in coords:
            raise ValueError(
                "coords must include 'coeffs' for SoftmaxWeightedSumFitter"
            )
        coeffs_raw = coords["coeffs"][1:]

        with self:
            coords_with_raw = dict(coords) if coords else {}
            coords_with_raw["coeffs_raw"] = coeffs_raw
            self.add_coords(coords_with_raw)

            X = pm.Data("X", X, dims=["obs_ind", "coeffs"])
            y_data = pm.Data("y", y, dims=["obs_ind", "treated_units"])

            beta = _softmax_simplex_weights(
                name="beta",
                prior=self.priors["beta_raw"],
                n_rows=y_data.shape[1],
                dims=["treated_units", "coeffs"],
            )

            mu = pm.Deterministic(
                "mu", pt.dot(X, beta.T), dims=["obs_ind", "treated_units"]
            )
            _graph_y_hat_prior(self).create_likelihood_variable(
                "y_hat", mu=mu, observed=y_data
            )


class SyntheticDifferenceInDifferencesWeightFitter(PyMCModel):
    r"""
    Bayesian weight fitter for Synthetic Difference-in-Differences.

    Encodes both the unit-weight module and the time-weight module in a single
    PyMC model. Unit weights balance control units against treated units in the
    pre-treatment period; time weights balance pre-treatment periods against
    post-treatment periods for control units. Both use the softmax-over-Normal-logits
    parameterization with a pinned reference level.

    The treatment effect is **not** estimated inside this model. It is computed
    analytically from the weight posteriors via the double-difference formula
    in the experiment class.

    Defines the PyMC model:

    .. math::
        \omega &= \mathrm{softmax}(0, \tilde{\omega}_2, \ldots, \tilde{\omega}_{N_\text{co}}) \\
        \bar{Y}_{\text{tr},t} &\sim \mathrm{Normal}(\omega_0 + \boldsymbol{\omega}^\top \mathbf{Y}_{\text{co},t},\; \sigma_\omega) \\
        \lambda &= \mathrm{softmax}(0, \tilde{\lambda}_2, \ldots, \tilde{\lambda}_{T_\text{pre}}) \\
        \bar{Y}_{i,\text{post}} &\sim \mathrm{Normal}(\lambda_0 + \boldsymbol{\lambda}^\top \mathbf{Y}_{i,\text{pre}},\; \sigma_\lambda)

    Notes
    -----
    This model implements the cut-posterior formulation of Bayesian SDiD.
    Modules 1 and 2 share no parameters and are
    conditionally independent given the data. Running them in a single MCMC
    call is a convenience; the important property is that no treatment-effect
    likelihood feeds back into the weight posteriors.

    The prior scales on the logits play the role of the regularization
    parameter in the frequentist SDiD:

    - ``omega_raw`` default ``sigma=1.0`` (``zeta_omega=1.0``): moderate
      regularization, allowing weights between SC-sparse and DiD-uniform.
    - ``lam_raw`` default ``sigma=100.0`` (``zeta_lambda=0.01``): essentially
      flat, letting time weights concentrate on the most informative
      pre-treatment periods.

    References
    ----------
    Arkhangelsky, D., Athey, S., Hirshberg, D. A., Imbens, G. W., &
    Wager, S. (2021). Synthetic Difference-in-Differences. *American
    Economic Review*, 111(12), 4088-4118.
    """  # noqa: W605

    default_priors: dict[str, Prior] = {}

    def fit(
        self,
        X: xr.DataArray | dict[str, xr.DataArray],
        y: xr.DataArray | dict[str, xr.DataArray],
        coords: dict[str, Any] | None = None,
    ) -> xr.DataTree:
        """Fit SDID mappings while retaining the ordinary model fit contract.

        Parameters
        ----------
        X : xarray.DataArray or dict of str to xarray.DataArray
            Predictor data for an ordinary fit or the SDID weight modules.
        y : xarray.DataArray or dict of str to xarray.DataArray
            Target data for an ordinary fit or the SDID weight modules.
        coords : dict, optional
            Coordinate metadata for the model.
        """
        if isinstance(X, dict) and isinstance(y, dict):
            return self.fit_mapping(X, y, coords)
        if isinstance(X, dict) or isinstance(y, dict):
            raise TypeError("X and y must either both be mappings or both be arrays")
        return super().fit(X, y, coords)

    def build_mapping(
        self,
        X: dict[str, xr.DataArray],
        y: dict[str, xr.DataArray],
        coords: dict[str, Any] | None = None,
    ) -> None:
        """Construct the unit- and time-weight graph without sampling.

        Parameters
        ----------
        X : dict of str to xarray.DataArray
            Unit- and time-weight design matrices.
        y : dict of str to xarray.DataArray
            Unit- and time-weight target arrays.
        coords : dict, optional
            Coordinate metadata shared by the two modules.
        """
        if (
            not X
            or not y
            or not all(
                isinstance(key, str) and isinstance(value, xr.DataArray)
                for data in (X, y)
                for key, value in data.items()
            )
        ):
            raise TypeError(
                "X and y must be non-empty dictionaries mapping strings to "
                "xarray.DataArray objects"
            )

        self._n_treated_units = 1
        self.build(X=X, y=y, coords=coords)

    def fit_mapping(
        self,
        X: dict[str, xr.DataArray],
        y: dict[str, xr.DataArray],
        coords: dict[str, Any] | None = None,
    ) -> xr.DataTree:
        """Fit the unit- and time-weight modules from labeled mapping inputs.

        Parameters
        ----------
        X : dict of str to xarray.DataArray
            Unit- and time-weight design matrices.
        y : dict of str to xarray.DataArray
            Unit- and time-weight target arrays.
        coords : dict, optional
            Coordinate metadata shared by the two modules.
        """
        self.build_mapping(X=X, y=y, coords=coords)
        self.sample_prior_predictive()
        return self.sample_posterior()

    def priors_from_data(self, X, y) -> dict[str, Any]:
        """
        Set default priors for unit and time weight modules.

        Parameters
        ----------
        X : dict
            Dict with keys ``"unit"`` and ``"time"``, each an :class:`xarray.DataArray`.
        y : dict
            Dict with keys ``"unit"`` and ``"time"``, each an :class:`xarray.DataArray`.

        Returns
        -------
        dict[str, Prior]
            Priors for omega_raw, lam_raw, omega0, lambda0, sigma_omega,
            sigma_lambda.
        """
        return {
            "omega_raw": Prior(
                "Normal",
                mu=0,
                sigma=1.0,
                dims=["coeffs_raw"],
            ),
            "lam_raw": Prior(
                "Normal",
                mu=0,
                sigma=100.0,
                dims=["obs_ind_raw"],
            ),
            "omega0": Prior("Normal", mu=0, sigma=5.0),
            "lambda0": Prior("Normal", mu=0, sigma=5.0),
            "sigma_omega": Prior("HalfNormal", sigma=1.0),
            "sigma_lambda": Prior("HalfNormal", sigma=1.0),
        }

    def build_model(self, X, y, coords: dict[str, Any] | None) -> None:
        """
        Build the PyMC model with both unit-weight and time-weight modules.

        Parameters
        ----------
        X : dict
            Mapping with ``"unit"`` and ``"time"`` design matrices for the
            unit-weight and time-weight modules respectively.
        y : dict
            Mapping with ``"unit"`` and ``"time"`` outcome arrays for the
            unit-weight and time-weight modules respectively.
        coords : dict or None
            Coordinate names for the model's named dimensions.
        """
        with self:
            self.add_coords(coords)

            # Data
            X_unit = pm.Data("X_unit", X["unit"], dims=["obs_ind", "coeffs"])
            y_unit = pm.Data("y_unit", y["unit"], dims=["obs_ind"])
            X_time = pm.Data("X_time", X["time"], dims=["coeffs", "obs_ind"])
            y_time = pm.Data("y_time", y["time"], dims=["coeffs"])

            # Module 1: Unit weights
            omega = _softmax_simplex_weights(
                name="omega",
                prior=self.priors["omega_raw"],
                n_rows=1,
                dims=["coeffs"],
            )  # shape (N_co,) — 1D from helper when n_rows=1
            omega0 = self.priors["omega0"].create_variable("omega0")
            sigma_omega = self.priors["sigma_omega"].create_variable("sigma_omega")
            mu_omega = omega0 + pt.dot(X_unit, omega)
            pm.Normal("omega_match", mu=mu_omega, sigma=sigma_omega, observed=y_unit)

            # Module 2: Time weights
            lam = _softmax_simplex_weights(
                name="lam",
                prior=self.priors["lam_raw"],
                n_rows=1,
                dims=["obs_ind"],
            )  # shape (T_pre,) — 1D from helper when n_rows=1
            lambda0 = self.priors["lambda0"].create_variable("lambda0")
            sigma_lambda = self.priors["sigma_lambda"].create_variable("sigma_lambda")
            mu_lambda = lambda0 + pt.dot(X_time, lam)
            pm.Normal("lambda_match", mu=mu_lambda, sigma=sigma_lambda, observed=y_time)


class InstrumentalVariableRegression(PyMCModel):
    """Custom PyMC model for instrumental linear regression.

    Parameters
    ----------
    sample_kwargs : dict, optional
        Keyword arguments forwarded to :func:`pymc.sample`.
    priors : dict, optional
        Prior configuration used by the model.
    prior_sample_kwargs : dict, optional
        Prior sampling configuration retained when cloning the model.

    Examples
    --------
    >>> import causalpy as cp
    >>> import numpy as np
    >>> from causalpy.pymc_models import InstrumentalVariableRegression
    >>> N = 10
    >>> e1 = np.random.normal(0, 3, N)
    >>> e2 = np.random.normal(0, 1, N)
    >>> Z = np.random.uniform(0, 1, N)
    >>> ## Ensure the endogeneity of the the treatment variable
    >>> X = -1 + 4 * Z + e2 + 2 * e1
    >>> y = 2 + 3 * X + 3 * e1
    >>> t = X.reshape(10, 1)
    >>> y = y.reshape(10, 1)
    >>> Z = np.asarray([[1, Z[i]] for i in range(0, 10)])
    >>> X = np.asarray([[1, X[i]] for i in range(0, 10)])
    >>> COORDS = {"instruments": ["Intercept", "Z"], "covariates": ["Intercept", "X"]}
    >>> sample_kwargs = {
    ...     "tune": 5,
    ...     "draws": 10,
    ...     "chains": 2,
    ...     "cores": 1,
    ...     "target_accept": 0.95,
    ...     "progressbar": False,
    ... }
    >>> iv_reg = InstrumentalVariableRegression(sample_kwargs=sample_kwargs)
    >>> _ = iv_reg.fit(
    ...     X,
    ...     Z,
    ...     y,
    ...     t,
    ...     COORDS,
    ...     {
    ...         "mus": [[-2, 4], [0.5, 3]],
    ...         "sigmas": [1, 1],
    ...         "eta": 2,
    ...         "lkj_sd": 1,
    ...     },
    ...     None,
    ... )
    """

    #: The IV graph's multivariate likelihood has no prior predictive path
    #: wired up yet; routing one through ``ppc_sampler="pymc"`` is tracked as
    #: a follow-up (issue #1092).
    supports_prior_predictive = False

    def __init__(
        self,
        sample_kwargs: dict[str, Any] | None = None,
        priors: dict[str, Any] | None = None,
        prior_sample_kwargs: dict[str, Any] | None = None,
    ) -> None:
        """Configure IV sampling defaults.

        Parameters
        ----------
        sample_kwargs : dict, optional
            Keyword arguments forwarded to :func:`pymc.sample`.
        priors : dict, optional
            Prior configuration passed to the base model.
        prior_sample_kwargs : dict, optional
            Prior sampling configuration retained when cloning the model.
        """
        kwargs = {} if sample_kwargs is None else dict(sample_kwargs)
        # TEMPORARY: avoid macOS arm64/Python 3.14 PyMC 6.0.1–6.2.0 IV fork-worker crashes (CausalPy #1044, https://github.com/pymc-devs/pymc/issues/8377); remove per #1067 only after the upstream fix is verified and the supported floor excludes this range.
        if kwargs.get("cores") is None:
            kwargs["cores"] = 1
        super().__init__(
            sample_kwargs=kwargs, priors=priors, prior_sample_kwargs=prior_sample_kwargs
        )

    def build_model(  # type: ignore
        self,
        X: np.ndarray,
        Z: np.ndarray,
        y: np.ndarray,
        t: np.ndarray,
        coords: dict[str, Any],
        priors: dict[str, Any],
        vs_prior_type: Literal["spike_and_slab", "horseshoe", "normal"] | None = None,
        vs_hyperparams: dict[str, Any] | None = None,
        binary_treatment: bool = False,
    ) -> None:
        """Specify model with treatment regression and focal regression
        data and priors.

        Parameters
        ----------
        X : numpy.ndarray
            Array used to predict our outcome y.
        Z : numpy.ndarray
            Array used to predict our treatment variable t.
        y : numpy.ndarray
            Array of values representing our focal outcome y.
        t : numpy.ndarray
            Array representing the treatment t of which we're interested
            in estimating the causal impact.
        coords : dict
            Dictionary with the coordinate names for our instruments and
            covariates.
        priors : dict
            Dictionary of priors for the mus and sigmas of both
            regressions. Example: ``priors = {"mus": [0, 0],
            "sigmas": [1, 1], "eta": 2, "lkj_sd": 2}``.
        vs_prior_type : {"spike_and_slab", "horseshoe", "normal"}, optional
            Optional variable-selection prior type. ``None`` falls back to
            standard normal priors.
        vs_hyperparams : dict, optional
            Hyperparameters for the variable-selection prior. Only consulted
            when ``vs_prior_type`` is set. With ``outcome=True``, spike-and-slab
            uses shared ``pi_alpha``/``pi_beta`` inclusion-probability shapes;
            ``expected_model_size`` is unsupported because an absolute count
            cannot be shared across equations. Use ``outcome=False`` to apply
            an expected size to the treatment equation only.
        binary_treatment : bool, default False
            Whether the treatment ``t`` is binary; selects the relevant
            likelihood term.
        """

        # --- Priors ---
        with self:
            self.add_coords(coords)

            if vs_prior_type and ("mus" in priors or "sigmas" in priors):
                warnings.warn(
                    "Variable selection priors specified. "
                    "The 'mus' and 'sigmas' in the priors dict will be ignored "
                    "for beta coefficients in the treatment equation."
                    "Only 'eta' and 'lkj_sd' will be used from the priors dict"
                    "where applicable.",
                    stacklevel=2,
                )

            # Create coefficient priors
            if vs_prior_type:
                if vs_hyperparams is None:
                    vs_hyperparams = {}
                if (
                    vs_prior_type == "spike_and_slab"
                    and vs_hyperparams.get("outcome", False)
                    and {"expected_model_size", "pi_concentration"}
                    & vs_hyperparams.keys()
                ):
                    raise ValueError(
                        "expected_model_size and pi_concentration are unsupported "
                        "with outcome=True: an absolute expected count cannot be "
                        "shared across treatment and outcome equations. Use "
                        "pi_alpha/pi_beta for a shared inclusion-probability prior, "
                        "or outcome=False for treatment-only selection."
                    )
                # Use variable selection priors
                self.vs_prior_treatment = VariableSelectionPrior(
                    vs_prior_type, vs_hyperparams
                )
                self.vs_prior_outcome = VariableSelectionPrior(
                    vs_prior_type, vs_hyperparams
                )

                beta_t = self.vs_prior_treatment.create_prior(
                    name="beta_t", n_params=Z.shape[1], dims="instruments", X=Z
                )
                if vs_hyperparams.get("outcome", False):
                    beta_z = self.vs_prior_outcome.create_prior(
                        name="beta_z", n_params=X.shape[1], dims="covariates", X=X
                    )
                else:  # Fallback to standard normal priors for outcome
                    beta_z = pm.Normal(
                        name="beta_z",
                        mu=priors["mus"][1],
                        sigma=priors["sigmas"][1],
                        dims="covariates",
                    )
            else:
                # Use standard normal priors
                beta_t = pm.Normal(
                    name="beta_t",
                    mu=priors["mus"][0],
                    sigma=priors["sigmas"][0],
                    dims="instruments",
                )
                beta_z = pm.Normal(
                    name="beta_z",
                    mu=priors["mus"][1],
                    sigma=priors["sigmas"][1],
                    dims="covariates",
                )

            if binary_treatment:
                # Binary treatment formulation with correlated latent errors
                sigma_U = pm.Exponential("sigma_U", priors.get("sigma_U", 1.0))

                # Correlation/Sensitivity parameter with bounds
                # 'rho' represents the coupling between the Logistic latent error (V)
                # and the Normal outcome error (U).
                # Note: Because V follows a Standard Logistic distribution (heavy tails),
                # this value is not directly comparable to a Normal-Normal Pearson rho.
                # It acts as the sensitivity parameter in the Control Function approach.
                rho_lower = priors.get("rho_bounds", [-0.99, 0.99])[0]
                rho_upper = priors.get("rho_bounds", [-0.99, 0.99])[1]

                # Use tanh transform to keep correlation in valid range
                rho_unconstr = pm.Normal("rho_unconstr", 0, 0.5)
                rho = pm.Deterministic("rho", pm.math.tanh(rho_unconstr))

                # Clip to ensure numerical stability
                rho_clipped = pt.clip(rho, rho_lower + 0.01, rho_upper - 0.01)

                u = pm.Uniform("u", 0, 1, shape=X.shape[0])
                # 2. Transform to Standard Logistic space
                # This is the "residual" in the treatment equation
                V = pm.Deterministic("V", pt.log(u / (1 - u)))

                # Treatment equation (logit link for binary treatment)
                # much more stable than probit link in practice
                mu_treatment = pm.Deterministic("mu_t", pt.dot(Z, beta_t) + V)
                p_t = pm.math.invlogit(mu_treatment)
                pm.Bernoulli("likelihood_treatment", p=p_t, observed=t.flatten())

                # Conditional Outcome equation formulation
                mu_outcome = pm.Deterministic("mu_y", pt.dot(X, beta_z))
                sigma_v_logistic = pm.math.sqrt(pt.pi**2 / 3)
                expected_U = rho_clipped * (sigma_U / sigma_v_logistic) * V

                conditional_mu_y = mu_outcome + expected_U
                conditional_sigma_y = sigma_U * pm.math.sqrt(1 - rho_clipped**2)
                pm.Normal(
                    "likelihood_outcome",
                    mu=conditional_mu_y,
                    sigma=conditional_sigma_y,
                    observed=y.flatten(),
                )

            else:
                sd_dist = pm.Exponential.dist(priors["lkj_sd"], shape=2)
                chol, _, _ = pm.LKJCholeskyCov(
                    name="chol_cov",
                    eta=priors["eta"],
                    n=2,
                    sd_dist=sd_dist,
                )
                # compute and store the covariance matrix
                pm.Deterministic(name="cov", var=pt.dot(l=chol, r=chol.T))

                # --- Parameterization ---
                mu_y = pm.Deterministic(name="mu_y", var=pt.dot(X, beta_z))
                # focal regression
                mu_t = pm.Deterministic(name="mu_t", var=pt.dot(Z, beta_t))
                # instrumental regression
                mu = pm.Deterministic(
                    name="mu", var=pt.stack(tensors=(mu_y, mu_t), axis=1)
                )

                # --- Likelihood ---
                pm.MvNormal(
                    name="likelihood",
                    mu=mu,
                    chol=chol,
                    observed=np.stack(arrays=(y.flatten(), t.flatten()), axis=1),
                    shape=(X.shape[0], 2),
                )

    def sample_predictive_distribution(self, ppc_sampler: str | None = "jax") -> None:
        """Function to sample the Multivariate Normal posterior predictive
        Likelihood term in the IV class. This can be slow without
        using the JAX sampler compilation method. If using the
        JAX sampler it will sample only the posterior predictive distribution.
        If using the PYMC sampler if will sample both the prior
        and posterior predictive distributions.

        Parameters
        ----------
        ppc_sampler : {"jax", "pymc"}, optional
            Backend used for posterior predictive sampling. ``"jax"`` (the
            default) requires JAX and samples only the posterior predictive distribution; ``"pymc"`` is the fallback and additionally samples the prior predictive.
        """
        random_seed = self.sample_kwargs.get("random_seed", None)

        if ppc_sampler == "jax":
            if self.idata is not None:
                try:
                    import jax  # noqa: F401
                except ModuleNotFoundError as err:
                    raise ImportError(
                        "ppc_sampler='jax' requires JAX. Install jax or use "
                        "ppc_sampler='pymc'."
                    ) from err
                with self:
                    predictive = pm.sample_posterior_predictive(
                        self.idata,
                        random_seed=random_seed,
                        compile_kwargs={"mode": "JAX"},
                        extend_inferencedata=False,
                    )
                self.idata["posterior_predictive"] = predictive["posterior_predictive"]
        elif ppc_sampler == "pymc" and self.idata is not None:
            with self:
                self.idata = _extend_datatree_left(
                    self.idata, pm.sample_prior_predictive(random_seed=random_seed)
                )
                predictive = pm.sample_posterior_predictive(
                    self.idata,
                    random_seed=random_seed,
                    extend_inferencedata=False,
                )
            self.idata["posterior_predictive"] = predictive["posterior_predictive"]

    def build(  # type: ignore[override]
        self,
        X: np.ndarray,
        Z: np.ndarray,
        y: np.ndarray,
        t: np.ndarray,
        coords: dict[str, Any],
        priors: dict[str, Any],
        ppc_sampler: Literal["jax", "pymc"] | None = None,
        vs_prior_type: Literal["spike_and_slab", "horseshoe", "normal"] | None = None,
        vs_hyperparams: dict[str, Any] | None = None,
        binary_treatment: bool = False,
    ) -> None:
        """Construct the IV graph without sampling.

        Same signature as the historical fused ``fit``; sampling now happens
        in :meth:`sample_posterior`. Idempotent by skipping when the graph
        already exists.

        Parameters
        ----------
        X : numpy.ndarray
            Array used to predict the outcome ``y``.
        Z : numpy.ndarray
            Array used to predict the treatment variable ``t``.
        y : numpy.ndarray
            Focal outcome.
        t : numpy.ndarray
            Treatment whose causal impact is being estimated.
        coords : dict
            Coordinate names for the instruments and covariates.
        priors : dict
            Prior specification dictionary forwarded to :meth:`build_model`.
        ppc_sampler : {"jax", "pymc"}, optional
            Backend for posterior predictive sampling, applied at
            :meth:`sample_posterior` time. ``"jax"`` requires JAX and ``None``
            skips posterior-predictive sampling entirely.
        vs_prior_type : {"spike_and_slab", "horseshoe", "normal"}, optional
            Variable-selection prior type, forwarded to :meth:`build_model`.
        vs_hyperparams : dict, optional
            Hyperparameters for the variable-selection prior.
        binary_treatment : bool, default False
            Whether the treatment ``t`` is binary.

        Raises
        ------
        RuntimeError
            If the graph exists and the data arrays differ from those it was
            built with.
        """
        # Recorded even on the built early-return so a refit can change the
        # ppc backend: the graph is immutable, but the sampling-time choice
        # is not, and refitting only became possible with the lazy lifecycle.
        self._iv_ppc_sampler = ppc_sampler
        fingerprint = _design_fingerprint(X, Z, y, t)
        if self._built:
            if fingerprint != self._built_input_fingerprint:
                raise RuntimeError(
                    "This model is already built with different inputs. The "
                    "PyMC graph is built exactly once per instance; assign a "
                    "fresh model instance instead of rebuilding."
                )
            return
        self.build_model(
            X, Z, y, t, coords, priors, vs_prior_type, vs_hyperparams, binary_treatment
        )
        self._built_input_fingerprint = fingerprint
        self._built = True

    def sample_posterior(self, **kwargs: Any) -> xr.DataTree:
        """Sample the IV posterior phase.

        Other Parameters
        ----------------
        **kwargs
            Keyword arguments override ``sample_kwargs``.

        Notes
        -----
        Posterior predictive sampling follows via
        :meth:`sample_predictive_distribution` using the ``ppc_sampler``
        recorded at :meth:`build` time (default ``None``, which skips it).
        """
        self.require_built()
        resolved = {**self.sample_kwargs, **kwargs}
        with self:
            post = pm.sample(**resolved)
            if post is None:
                raise RuntimeError("pm.sample() returned None")
            if self.idata is None:
                self.idata = post
            else:
                # Predictions from the previous posterior are invalid even
                # when this refit opts out of drawing their replacements.
                for group in (
                    "posterior_predictive",
                    "predictions",
                    "predictions_constant_data",
                ):
                    if group in self.idata.children:
                        del self.idata[group]
                self.idata["posterior"] = post["posterior"]
                if "sample_stats" in post.children:
                    self.idata["sample_stats"] = post["sample_stats"]
        self.sample_predictive_distribution(
            ppc_sampler=getattr(self, "_iv_ppc_sampler", None)
        )
        return self.idata

    def fit(  # type: ignore[override]
        self,
        X: np.ndarray,
        Z: np.ndarray,
        y: np.ndarray,
        t: np.ndarray,
        coords: dict[str, Any],
        priors: dict[str, Any],
        ppc_sampler: Literal["jax", "pymc"] | None = None,
        vs_prior_type: Literal["spike_and_slab", "horseshoe", "normal"] | None = None,
        vs_hyperparams: dict[str, Any] | None = None,
        binary_treatment: bool = False,
    ) -> xr.DataTree:
        """Build the graph if needed, then draw posterior samples.

        The IV model does not expose a prior predictive phase; see
        :attr:`supports_prior_predictive`.

        Parameters
        ----------
        X : numpy.ndarray
            Array used to predict the outcome ``y``.
        Z : numpy.ndarray
            Array used to predict the treatment variable ``t``.
        y : numpy.ndarray
            Focal outcome.
        t : numpy.ndarray
            Treatment whose causal impact is being estimated.
        coords : dict
            Coordinate names for the instruments and covariates.
        priors : dict
            Prior specification dictionary forwarded to :meth:`build_model`.
        ppc_sampler : {"jax", "pymc"}, optional
            Backend for posterior predictive sampling. ``"jax"`` requires JAX, ``"pymc"`` is the fallback, and ``None`` skips it.
        vs_prior_type : {"spike_and_slab", "horseshoe", "normal"}, optional
            Variable-selection prior type, forwarded to :meth:`build_model`.
        vs_hyperparams : dict, optional
            Hyperparameters for the variable-selection prior.
        binary_treatment : bool, default False
            Whether the treatment ``t`` is binary.
        """
        self.build(
            X=X,
            Z=Z,
            y=y,
            t=t,
            coords=coords,
            priors=priors,
            ppc_sampler=ppc_sampler,
            vs_prior_type=vs_prior_type,
            vs_hyperparams=vs_hyperparams,
            binary_treatment=binary_treatment,
        )
        return self.sample_posterior()


class PropensityScore(PyMCModel):
    r"""Custom PyMC model for inverse propensity score models.

    .. note:
        Generally, the `.fit()` method should be used rather than
        calling `.build_model()` directly.

    Defines the PyMC model

    .. math::
        \beta &\sim \mathrm{Normal}(0, 1) \\
        \sigma &\sim \mathrm{HalfNormal}(1) \\
        \mu &= X \cdot \beta \\
        p &= \text{logit}^{-1}(\mu) \\
        t &\sim \mathrm{Bernoulli}(p)

    Examples
    --------
    >>> import causalpy as cp
    >>> import numpy as np
    >>> from causalpy.pymc_models import PropensityScore
    >>> df = cp.load_data('nhefs')
    >>> X = df[["age", "race"]]
    >>> t = np.asarray(df["trt"])
    >>> ps = PropensityScore(sample_kwargs={"progressbar": False})
    >>> _ = ps.fit(X, t, coords={
    ...                 'coeffs': ['age', 'race'],
    ...                 'obs_ind': np.arange(df.shape[0])
    ...                },
    ...                prior={'b': [0, 1]},
    ... )
    """  # noqa: W605

    default_priors = {
        "b": Prior("Normal", mu=0, sigma=1, dims="coeffs"),
    }

    def build_model(  # type: ignore
        self,
        X: np.ndarray,
        t: np.ndarray,
        coords: dict[str, Any],
        prior: dict[str, Any] | None = None,
        noncentred: bool = True,
    ) -> None:
        """Define the PyMC propensity model.

        Parameters
        ----------
        X : numpy.ndarray
            Covariate matrix used to predict the treatment.
        t : numpy.ndarray
            Observed treatment indicator (0/1).
        coords : dict
            Coordinate names for named dimensions of the model.
        prior : dict, optional
            Prior specification overrides; see :attr:`default_priors` for
            the expected keys.
        noncentred : bool, default True
            Reserved for future non-centred parameterisations of the
            coefficient prior. Currently informational only.
        """
        with self:
            self.add_coords(coords)
            X_data = pm.Data("X", X, dims=["obs_ind", "coeffs"])
            t_data = pm.Data("t", t.flatten(), dims="obs_ind")
            b = self.priors["b"].create_variable("b")
            mu = pt.dot(X_data, b)
            p = pm.Deterministic("p", pm.math.invlogit(mu))
            pm.Bernoulli("t_pred", p=p, observed=t_data, dims="obs_ind")

    def build(  # type: ignore[override]
        self,
        X: np.ndarray,
        y: np.ndarray,
        coords: dict[str, Any] | None = None,
        prior: dict[str, Any] | None = None,
        noncentred: bool = True,
    ) -> None:
        """Construct the propensity graph without sampling.

        Parameters
        ----------
        X : numpy.ndarray
            Covariate matrix used to predict the treatment.
        y : numpy.ndarray
            Observed treatment indicator (0/1); named ``t`` elsewhere.
        coords : dict, optional
            Coordinate names for named dimensions of the model.
        prior : dict, optional
            Historical compatibility parameter; currently unused by
            :meth:`build_model`, which reads :attr:`priors`.
        noncentred : bool, default True
            Reserved for future non-centred parameterisations of the
            coefficient prior. Currently informational only.
        """
        fingerprint = _design_fingerprint(X, y)
        if self._built:
            if fingerprint != self._built_input_fingerprint:
                raise RuntimeError(
                    "This model is already built with different inputs. The "
                    "PyMC graph is built exactly once per instance; assign a "
                    "fresh model instance instead of rebuilding."
                )
            return
        self._n_treated_units = 1
        self.build_model(
            X,
            np.asarray(y),
            {} if coords is None else coords,
            prior,
            noncentred,
        )
        # The propensity graph names its treatment node "t", not "y", and
        # stores it flattened to 1-D.
        self._build_data_nodes = {
            "X": np.asarray(X),
            "t": np.asarray(y).ravel(),
        }
        self._built_input_fingerprint = fingerprint
        self._built = True

    def fit(  # type: ignore[override]
        self,
        X: np.ndarray,
        t: np.ndarray,
        coords: dict[str, Any],
        prior: dict[str, list] | None = None,
        noncentred: bool = True,
    ) -> xr.DataTree:
        """Build the graph if needed, then sample prior and posterior phases.

        Parameters
        ----------
        X : numpy.ndarray
            Covariate matrix used to predict the treatment.
        t : numpy.ndarray
            Observed treatment indicator (0/1).
        coords : dict
            Coordinate names for named dimensions of the model.
        prior : dict, optional
            Historical compatibility parameter; see :meth:`build`.
        noncentred : bool, default True
            Forwarded to :meth:`build`.
        """
        self.build(X=X, y=t, coords=coords, prior=prior, noncentred=noncentred)
        self.sample_prior_predictive()
        return self.sample_posterior()

    def fit_outcome_model(
        self,
        X_outcome: pd.DataFrame,
        y: pd.Series,
        coords: dict[str, Any],
        priors: dict[str, Any] | None = None,
        noncentred: bool = True,
        normal_outcome: bool = True,
        spline_component: bool = False,
        winsorize_boundary: float = 0.0,
        spline_knots: int = 30,
    ) -> tuple[xr.DataTree, pm.Model]:
        """
        Fit a Bayesian outcome model using covariates and previously estimated propensity scores.

        This function implements the second stage of a modular two-step causal inference procedure.
        It uses propensity scores extracted from a prior treatment model (via `self.fit()`) to adjust
        for confounding when estimating treatment effects on an outcome variable `y`.

        Parameters
        ----------
        X_outcome : array-like, shape (n_samples, n_covariates)
            Covariate matrix for the outcome model.

        y : array-like, shape (n_samples,)
            Observed outcome variable.

        coords : dict
            Coordinate dictionary for named dimensions in the PyMC model. Should include
            a key "outcome_coeffs" for `X_outcome`.

        priors : dict, optional
            Dictionary specifying priors for outcome model parameters:

                - "b_outcome": list [mean, std] for regression coefficients.
                - "sigma": standard deviation of the outcome noise (default 1).

        noncentred : bool, default True
            If True, use a non-centred parameterization for the outcome coefficients.

        normal_outcome : bool, default True
            If True, assume a Normal likelihood for the outcome.
            If False, use a Student-t likelihood with unknown degrees of freedom.

        spline_component : bool, default False
            If True, include a spline basis expansion on the propensity score to allow
            flexible (nonlinear) adjustment. Uses B-splines with 30 internal knots.

        winsorize_boundary : float, default 0.0
            If we wish to winsorize the propensity score this can be set to clip the high
            and low values of the propensity at 0 + winsorize_boundary and 1-winsorize_boundary

        spline_knots : int, default 30
            The number of knots we use in the 0 - 1 interval to create our spline function.

        Returns
        -------
        idata_outcome : :class:`xarray.DataTree`
            The posterior and prior predictive samples from the outcome model.

        model_outcome : :class:`pymc.Model <pymc.model.core.Model>`
            The PyMC model object.

        Raises
        ------
        AttributeError
            If the `self.idata` attribute is not available, which indicates that
            `fit()` (i.e., the treatment model) has not been called yet.

        Notes
        -----
        - This model uses a sampled version of the propensity score (`p`) from the
          posterior of the treatment model, randomly selecting one posterior draw
          per call. This term is estimated initially in the InversePropensity
          class initialisation.
        - The term `beta_ps[0] * p` captures both
          main effects of the propensity score.
        - Including spline adjustment enables modeling nonlinear relationships
          between the propensity score and the outcome.

        """
        if priors is None:
            priors = {
                "b_outcome": [0, 1],
                "sigma": 1,
                "beta_ps": [0, 1],
            }
        if not hasattr(self, "idata"):
            raise AttributeError(
                """Object is missing required attribute 'idata'
                                 so cannot proceed. Call fit() first"""
            )
        propensity_scores = az.extract(self.idata)["p"]
        random_seed = self.sample_kwargs.get("random_seed", None)

        with pm.Model(coords=coords) as model_outcome:
            X_data_outcome = pm.Data("X_outcome", X_outcome)
            Y_data_ = pm.Data("Y", y)

            if noncentred:
                mu_beta, sigma_beta = priors["b_outcome"]
                beta_std = pm.Normal("beta_std", 0, 1, dims="outcome_coeffs")
                beta = pm.Deterministic(
                    "beta_", mu_beta + sigma_beta * beta_std, dims="outcome_coeffs"
                )
            else:
                beta = pm.Normal(
                    "beta_",
                    priors["b_outcome"][0],
                    priors["b_outcome"][1],
                    dims="outcome_coeffs",
                )

            beta_ps = pm.Normal("beta_ps", priors["beta_ps"][0], priors["beta_ps"][1])

            chosen = np.random.choice(range(propensity_scores.shape[1]))
            p = propensity_scores[:, chosen].values
            p = np.clip(p, winsorize_boundary, 1 - winsorize_boundary)

            mu_outcome = pm.math.dot(X_data_outcome, beta) + beta_ps * p

            if spline_component:
                beta_ps_spline = pm.Normal(
                    "beta_ps_spline",
                    priors["beta_ps"][0],
                    priors["beta_ps"][1],
                    size=spline_knots + 4,
                )
                B = dmatrix(
                    "bs(ps, knots=knots, degree=3, include_intercept=True, lower_bound=0, upper_bound=1) - 1",
                    {"ps": p, "knots": np.linspace(0, 1, spline_knots)},
                )
                B_f = np.asarray(B, order="F")
                splines_summed = pm.Deterministic(
                    "spline_features", pm.math.dot(B_f, beta_ps_spline.T)
                )
                mu_outcome = pm.math.dot(X_data_outcome, beta) + splines_summed

            sigma = pm.HalfNormal("sigma", priors["sigma"])

            if normal_outcome:
                _ = pm.Normal("like", mu_outcome, sigma, observed=Y_data_)
            else:
                nu = pm.Exponential("nu", lam=1 / 10)
                _ = pm.StudentT(
                    "like", nu=nu, mu=mu_outcome, sigma=sigma, observed=Y_data_
                )

            idata_outcome = pm.sample_prior_predictive(random_seed=random_seed)
            idata_outcome.update(pm.sample(**self.sample_kwargs))

        return idata_outcome, model_outcome


class BayesianBasisExpansionTimeSeries(PyMCModel):
    r"""
    Bayesian Structural Time Series Model.

    This model allows for the inclusion of trend, seasonality (via Fourier series),
    and optional exogenous regressors.

    .. math::
        \text{trend} &\sim \text{LinearTrend}(...) \\
        \text{seasonality} &\sim \text{YearlyFourier}(...) \\
        \beta &\sim \mathrm{Normal}(0, \sigma_{\beta}) \quad \text{(if X is provided)} \\
        \sigma &\sim \mathrm{HalfNormal}(\sigma_{err}) \\
        \mu &= \text{trend_component} + \text{seasonality_component} + X \cdot \beta \quad \text{(if X is provided)} \\
        y &\sim \mathrm{Normal}(\mu, \sigma)

    Parameters
    ----------
    n_order : int, optional
        The number of Fourier components for the yearly seasonality. Defaults to 3.
        Only used if seasonality_component is None.
    n_changepoints_trend : int, optional
        The number of changepoints for the linear trend component. Defaults to 10.
        Only used if trend_component is None.
    prior_sigma : float, optional
        Explicit scale of the HalfNormal observation-noise prior. If None, use the fitted outcome scale when ``auto_scale_priors=True``, or the legacy scale 5 otherwise. A ``sigma`` entry in ``priors`` takes precedence.
    trend_component : Optional[Any], optional
        A custom trend component model. If None, the default pymc-marketing LinearTrend component is used.
        Must have an `apply(time_data)` method that returns a PyMC tensor.
    seasonality_component : Optional[Any], optional
        A custom seasonality component model. If None, the default pymc-marketing YearlyFourier component is used.
        Must have an `apply(time_data)` method that returns a PyMC tensor.
    sample_kwargs : dict, optional
        A dictionary of kwargs that get unpacked and passed to the
        :func:`pymc.sample` function. Defaults to an empty dictionary.
    priors : dict, optional
        Explicit :class:`pymc_extras.prior.Prior` overrides keyed by ``beta`` (dimensions ``coeffs``), ``sigma`` (``treated_units``), ``delta`` (``changepoint``), or ``fourier_beta`` (``fourier``). Component overrides apply only to the built-in components; custom components retain their own priors.
    prior_sample_kwargs : dict, optional
        A dictionary of kwargs that get unpacked and passed to the
        :func:`pymc.sample_prior_predictive` function when the prior phase
        runs. Defaults to ``{"draws": 500}`` plus the posterior
        ``random_seed`` if ``None``.
    auto_scale_priors : bool, optional
        Calibrate built-in priors using the fitted data only. Defaults to True. Set False to retain the legacy fixed scales, including HalfNormal(5) noise unless explicitly overridden.

    Notes
    -----
    Automatic calibration is an empirical-Bayes reference default, not a substitute for prior predictive checks or domain knowledge. In an InterruptedTimeSeries experiment only pre-intervention data reach this model. Let ``s`` be the fitted outcome sample standard deviation and ``s_t`` the sample standard deviation of fitted elapsed times in years. Noise uses HalfNormal(s), using total outcome variation as a reference scale rather than estimating residual noise. Regression coefficient scales use the largest absolute outcome divided by each design column's root mean square, including an intercept; each coefficient's individual fitted RMS contribution then has that outcome-magnitude scale.

    Fourier coefficients use Laplace scale ``s / sqrt(2 * n_order)``. Since each sine/cosine pair has squared basis norm 1 and a Laplace variance is twice its squared scale, the pointwise seasonal prior SD is ``s``. For ``M = n_changepoints_trend``, the initial slope uses Laplace scale ``s / (sqrt(2) * s_t)``, making its expected sample variance over the fitted dates equal to ``s**2``, independently of ``M``. The remaining ``M - 1`` slope changes use scale ``s / (sqrt(2 * (M - 1)) * s_t)``. Each hinge has sample SD at most ``s_t``, so their aggregate expected sample variance is at most ``s**2``, and total trend expected sample variance is at most ``2 * s**2``. A single distinct fitted date uses a one-day time scale. These are reference scales for component contributions, not guarantees of local coefficient recovery or calibrated uncertainty.

    A constant, numerically constant, or singleton outcome has no estimable spread: its largest absolute value is used instead, or 1 for an all-zero outcome, with a warning. This fallback keeps prior scales finite; it does not ensure an identifiable or well-behaved posterior for noiseless data. Zero design columns use a denominator of 1. Predictions retain the original outcome units. Custom components are never rescaled; their priors must be calibrated by the caller.
    """  # noqa: W605

    default_priors = {
        "beta": Prior("Normal", mu=0, sigma=10, dims="coeffs"),
        "sigma": Prior("HalfNormal", sigma=5, dims="treated_units"),
        "delta": Prior("Laplace", mu=0, b=0.25, dims="changepoint"),
        "fourier_beta": Prior("Laplace", mu=0, b=1, dims="fourier"),
    }

    def __init__(
        self,
        n_order: int = 3,
        n_changepoints_trend: int = 10,
        prior_sigma: float | None = None,
        trend_component: Any | None = None,
        seasonality_component: Any | None = None,
        sample_kwargs: dict[str, Any] | None = None,
        priors: dict[str, Any] | None = None,
        prior_sample_kwargs: dict[str, Any] | None = None,
        *,
        auto_scale_priors: bool = True,
    ):
        super().__init__(
            sample_kwargs=sample_kwargs,
            priors=priors,
            prior_sample_kwargs=prior_sample_kwargs,
        )

        # Warn that this is experimental
        warnings.warn(
            "BayesianBasisExpansionTimeSeries is experimental and its API may change in future versions. "
            "Not recommended for production use.",
            FutureWarning,
            stacklevel=2,
        )

        # Store original configuration parameters
        self.n_order = n_order
        self.n_changepoints_trend = n_changepoints_trend
        self.prior_sigma = prior_sigma
        if prior_sigma is not None and (
            not np.isfinite(prior_sigma) or prior_sigma <= 0
        ):
            raise ValueError("prior_sigma must be finite and strictly positive.")
        if prior_sigma is not None and "sigma" not in (priors or {}):
            self.priors["sigma"] = Prior(
                "HalfNormal", sigma=prior_sigma, dims="treated_units"
            )
        self.auto_scale_priors = auto_scale_priors
        self._first_fit_timestamp: pd.Timestamp | None = None
        self._exog_var_names: list[str] | None = None

        # Store custom components (fix the bug where they were swapped)
        self._custom_trend_component = trend_component
        self._custom_seasonality_component = seasonality_component

        # Initialize and validate components
        self._trend_component = None
        self._seasonality_component = None
        self._validate_and_initialize_components()

    def _clone(self, priors: dict[str, Any] | None = None) -> "PyMCModel":
        """Create a fresh, unfitted copy with the same configuration.

        ``priors`` overrides the stored user priors on the copy; omitting it
        preserves them. See :meth:`PyMCModel._clone`.
        """
        return type(self)(
            n_order=self.n_order,
            n_changepoints_trend=self.n_changepoints_trend,
            prior_sigma=self.prior_sigma,
            trend_component=self._custom_trend_component,
            seasonality_component=self._custom_seasonality_component,
            sample_kwargs=dict(self.sample_kwargs),
            prior_sample_kwargs=dict(self.prior_sample_kwargs),
            priors=self._user_priors if priors is None else priors,
            auto_scale_priors=self.auto_scale_priors,
        )

    def priors_from_data(self, X, y) -> dict[str, Any]:
        """Calibrate stock priors from fitted inputs, preserving explicit choices.

        Parameters
        ----------
        X : xarray.DataArray
            Fitted design with datetime ``obs_ind`` and ``coeffs`` dimensions.
        y : xarray.DataArray
            Fitted single-outcome observations.

        Returns
        -------
        dict[str, Prior]
            Data-dependent defaults. User overrides are merged last by ``build``.
        """
        priors = {}
        if self.auto_scale_priors:
            if isinstance(X, dict) or isinstance(y, dict):
                raise TypeError(
                    "BayesianBasisExpansionTimeSeries requires DataArray inputs"
                )
            values = np.asarray(y, dtype=float)
            design = np.asarray(X, dtype=float)
            if (
                values.size == 0
                or not np.isfinite(values).all()
                or not np.isfinite(design).all()
            ):
                raise ValueError(
                    "Prior calibration requires non-empty, finite fitted outcomes and finite predictors."
                )
            if values.ndim != 2 or values.shape[1] != 1:
                raise ValueError(
                    "BayesianBasisExpansionTimeSeries requires one treated outcome."
                )
            magnitude = float(np.max(np.abs(values)))
            # Normalize first so squares do not overflow for large outcome units.
            relative_spread = (
                float(np.std(values / magnitude, ddof=1))
                if magnitude > 0 and len(values) > 1
                else 0.0
            )
            spread = magnitude * relative_spread
            if relative_spread <= np.finfo(float).eps:
                spread = magnitude or 1.0
                warnings.warn(
                    "Cannot estimate the fitted outcome spread: the series is constant, numerically constant, or has fewer than two observations. Using its absolute magnitude (or 1 for all-zero data) to calibrate priors.",
                    UserWarning,
                    stacklevel=2,
                )
            level_scale = magnitude or spread
            column_magnitudes = np.max(np.abs(design), axis=0)
            safe_magnitudes = np.where(column_magnitudes > 0, column_magnitudes, 1.0)
            rms = safe_magnitudes * np.sqrt(
                np.mean((design / safe_magnitudes) ** 2, axis=0)
            )
            rms = np.where(rms > 0, rms, 1.0)
            dates = pd.DatetimeIndex(X.coords["obs_ind"].values)
            time_scale = (
                float(np.std((dates - dates[0]).days / 365.25, ddof=1))
                if len(dates) > 1
                else 0.0
            )
            time_scale = time_scale or 1 / 365.25
            priors = {
                "beta": Prior("Normal", mu=0, sigma=level_scale / rms, dims="coeffs"),
                "sigma": Prior("HalfNormal", sigma=spread, dims="treated_units"),
            }
            if self._custom_trend_component is None:
                n_changes = self.n_changepoints_trend - 1
                trend_scales = np.full(
                    self.n_changepoints_trend,
                    spread / time_scale / np.sqrt(2 * max(n_changes, 1)),
                )
                # The initial slope is not a changepoint increment: its contribution scale is independent of how many knots are added.
                trend_scales[0] = spread / time_scale / np.sqrt(2)
                priors["delta"] = Prior(
                    "Laplace",
                    mu=0,
                    b=xr.DataArray(trend_scales, dims="changepoint"),
                    dims="changepoint",
                )
            if self._custom_seasonality_component is None:
                priors["fourier_beta"] = Prior(
                    "Laplace",
                    mu=0,
                    b=spread / np.sqrt(2 * self.n_order),
                    dims="fourier",
                )
            # A subclass's declared default is itself an explicit modeling choice.
            priors = {
                key: value
                for key, value in priors.items()
                if self.default_priors.get(key)
                is BayesianBasisExpansionTimeSeries.default_priors[key]
            }
        if self.prior_sigma is not None:
            priors["sigma"] = Prior(
                "HalfNormal", sigma=self.prior_sigma, dims="treated_units"
            )
        return priors

    def _validate_and_initialize_components(self):
        """
        Validate custom components only. Optional dependencies are imported lazily
        when default components are actually needed.
        """
        # Validate custom components have required methods
        if self._custom_trend_component is not None and not hasattr(
            self._custom_trend_component, "apply"
        ):
            raise ValueError(
                "Custom trend_component must have an 'apply' method that accepts time data "
                "and returns a PyMC tensor."
            )

        if self._custom_seasonality_component is not None and not hasattr(
            self._custom_seasonality_component, "apply"
        ):
            raise ValueError(
                "Custom seasonality_component must have an 'apply' method that accepts time data "
                "and returns a PyMC tensor."
            )

    def _get_trend_component(self):
        """Get the trend component, creating default if needed."""
        if self._custom_trend_component is not None:
            return self._custom_trend_component

        # Create default trend component (lazy import of pymc-marketing)
        if self._trend_component is None:
            try:
                from pymc_marketing.mmm import LinearTrend
            except ImportError as err:
                raise ImportError(
                    "BayesianBasisExpansionTimeSeries requires pymc-marketing when default trend "
                    "component is used. Install it with `pip install pymc-marketing`."
                ) from err
            self._trend_component = LinearTrend(
                n_changepoints=self.n_changepoints_trend,
                priors={"delta": deepcopy(self.priors["delta"])},
            )
        return self._trend_component

    def _get_seasonality_component(self):
        """Get the seasonality component, creating default if needed."""
        if self._custom_seasonality_component is not None:
            return self._custom_seasonality_component

        # Create default seasonality component (lazy import of pymc-marketing)
        if self._seasonality_component is None:
            try:
                from pymc_marketing.mmm import YearlyFourier
            except ImportError as err:
                raise ImportError(
                    "BayesianBasisExpansionTimeSeries requires pymc-marketing when default seasonality "
                    "component is used. Install it with `pip install pymc-marketing`."
                ) from err
            self._seasonality_component = YearlyFourier(
                n_order=self.n_order, prior=deepcopy(self.priors["fourier_beta"])
            )
        return self._seasonality_component

    def _prepare_time_and_exog_features(
        self,
        X: xr.DataArray | None,
    ) -> tuple[np.ndarray, np.ndarray, xr.DataArray | None, int]:
        """
        Prepares time features and processes exogenous variables from X.

        Parameters
        ----------
        X : xarray.DataArray or None
            Input features with dims ["obs_ind", "coeffs"]. The obs_ind coordinate
            must contain datetime values. Can be None or have 0 columns if no
            exogenous variables.

        Returns
        -------
        tuple
            ``(time_for_trend, time_for_seasonality, X_for_pymc, num_obs)``:

            - time_for_trend: numpy array of time values for trend component
            - time_for_seasonality: numpy array of day-of-year values
            - X_for_pymc: xarray DataArray for exogenous vars, or None if no exog vars
            - num_obs: number of observations
        """
        if X is None:
            raise ValueError(
                "X cannot be None. Pass an empty DataArray if no exog vars."
            )

        if not isinstance(X, xr.DataArray):
            raise TypeError("X must be an xarray DataArray.")

        # Extract datetime index from X coordinates
        if "obs_ind" not in X.coords:
            raise ValueError("X must have 'obs_ind' coordinate.")

        obs_ind_vals = X.coords["obs_ind"].values
        if len(obs_ind_vals) == 0:
            raise ValueError("X must have at least one observation.")

        # Check if obs_ind contains datetime values
        if not isinstance(obs_ind_vals[0], (np.datetime64, pd.Timestamp)):
            raise ValueError(
                "X.coords['obs_ind'] must contain datetime values (np.datetime64 or pd.Timestamp)."
            )

        datetime_index = pd.DatetimeIndex(obs_ind_vals)
        num_obs = len(datetime_index)

        # Extract coefficient names from X coordinates
        exog_names: list[str] = []
        if "coeffs" in X.coords:
            coeffs_vals = X.coords["coeffs"].values
            if len(coeffs_vals) > 0:
                exog_names = list(coeffs_vals)

        # Validate dimensions
        if X.shape[0] != num_obs:
            raise ValueError(
                f"Shape mismatch: X has {X.shape[0]} rows but datetime_index has {num_obs} entries."
            )

        if X.shape[1] != len(exog_names):
            raise ValueError(
                f"Mismatch: X has {X.shape[1]} columns, but {len(exog_names)} coefficient names provided."
            )

        # Set or validate self._exog_var_names
        if X.shape[1] > 0:
            if self._exog_var_names is None:
                self._exog_var_names = exog_names
            elif self._exog_var_names != exog_names:
                raise ValueError(
                    f"Exogenous variable names mismatch. Model fit with {self._exog_var_names}, "
                    f"but current call provides {exog_names}."
                )
        elif self._exog_var_names is None:
            # No exog vars in this call, and none set before
            self._exog_var_names = []

        # Set first fit timestamp if not set
        if self._first_fit_timestamp is None:
            self._first_fit_timestamp = datetime_index[0]

        # Compute time features (these are numpy arrays)
        time_for_trend = (
            (datetime_index - self._first_fit_timestamp).days / 365.25
        ).values
        time_for_seasonality = datetime_index.dayofyear.values

        # Determine X to use for PyMC (return as xarray or None)
        X_for_pymc: xr.DataArray | None = None
        if self._exog_var_names and X.shape[1] > 0:
            X_for_pymc = X  # Keep as xarray
        # else: no exog vars, return None

        return time_for_trend, time_for_seasonality, X_for_pymc, num_obs

    def build(
        self,
        X: xr.DataArray | dict[str, xr.DataArray],
        y: xr.DataArray | dict[str, xr.DataArray],
        coords: dict[str, Any] | None = None,
    ) -> None:
        """Construct the graph and record the time-feature data nodes.

        Parameters
        ----------
        X : xarray.DataArray
            Input features with dims ["obs_ind", "coeffs"]; obs_ind must be
            datetimes.
        y : xarray.DataArray
            Target variable with dims ["obs_ind", "treated_units"].
        coords : dict, optional
            Coordinates dictionary; must contain "datetime_index".

        Notes
        -----
        The trend/seasonality inputs live under their own ``pm.Data`` names,
        so they are added to :attr:`_build_data_nodes` for
        :meth:`_rearm_fit_data`.
        """
        already_built = self._built
        if not already_built:
            self._trend_component = None
            self._seasonality_component = None
        super().build(X=X, y=y, coords=coords)
        if already_built:
            # Base build() was a no-op (graph exists); reading back shared
            # nodes now would record whatever forecast window predict() last
            # conditioned on instead of the training design.
            return
        # The graph's trend/seasonality inputs are derived from X at build
        # time and stored under their own pm.Data node names; record them so
        # _rearm_fit_data() can restore them after predict() re-purposes the
        # nodes for forecast-window conditioning.
        self._build_data_nodes.update(
            {
                name: self.named_vars[name].get_value()
                for name in ("t_trend_data", "t_season_data")
                if name in self.named_vars
            }
        )

    def build_model(
        self,
        X: xr.DataArray | dict[str, xr.DataArray],
        y: xr.DataArray | dict[str, xr.DataArray],
        coords: dict[str, Any] | None,
    ) -> None:
        """
        Defines the PyMC model.

        Parameters
        ----------
        X : xarray.DataArray
            Input features with dims ["obs_ind", "coeffs"]. Can have 0 columns if
            no exogenous variables. The obs_ind coordinate must contain datetime values.
        y : xarray.DataArray
            Target variable with dims ["obs_ind", "treated_units"].
        coords : dict, optional
            Coordinates dictionary. Can contain "datetime_index" for backwards compatibility,
            but datetime is preferentially extracted from X.coords['obs_ind'].
        """
        if isinstance(X, dict) or isinstance(y, dict):
            raise TypeError(
                "BayesianBasisExpansionTimeSeries requires DataArray inputs"
            )
        # Prepare time features and validate X
        # This extracts datetime from X.coords['obs_ind'] and validates exog vars
        (
            time_for_trend,
            time_for_seasonality,
            X_for_pymc,  # xarray DataArray or None
            num_obs,
        ) = self._prepare_time_and_exog_features(X)

        # Build model coordinates
        model_coords = {
            "obs_ind": np.arange(num_obs),
            "treated_units": ["unit_0"],
        }

        # Add coeffs coordinate if we have exogenous variables
        if self._exog_var_names:
            model_coords["coeffs"] = self._exog_var_names

        with self:
            self.add_coords(model_coords)

            # Time data for trend and seasonality
            t_trend_data = pm.Data(
                "t_trend_data",
                time_for_trend,
                dims="obs_ind",
            )
            t_season_data = pm.Data(
                "t_season_data",
                time_for_seasonality,
                dims="obs_ind",
            )

            # Get validated components
            trend_component_instance = self._get_trend_component()
            seasonality_component_instance = self._get_seasonality_component()

            # Seasonal component
            season_component = pm.Deterministic(
                "season_component",
                _call_seasonality_component_apply(
                    seasonality_component_instance, t_season_data
                ),
                dims="obs_ind",
            )

            # Trend component
            trend_component_values = _call_time_component_apply(
                trend_component_instance, t_trend_data
            )
            trend_component = pm.Deterministic(
                "trend_component",
                trend_component_values,
                dims="obs_ind",
            )

            # Initialize mu with trend and seasonality
            mu_ = trend_component + season_component

            # Exogenous regressors (optional)
            if X_for_pymc is not None:
                # Use xarray directly with pm.Data
                X_data = pm.Data("X", X_for_pymc, dims=["obs_ind", "coeffs"])
                beta = self.priors["beta"].create_variable("beta")
                mu_ = mu_ + pm.math.dot(X_data, beta)

            # Make mu_ an explicit deterministic variable with treated_units dimension
            # Expand dims to include treated_units for consistency with other models
            mu = pm.Deterministic("mu", mu_[:, None], dims=["obs_ind", "treated_units"])

            # Likelihood - also with treated_units dimension
            # Use xarray directly with pm.Data
            sigma = self.priors["sigma"].create_variable("sigma")
            y_data = pm.Data("y", y, dims=["obs_ind", "treated_units"])
            pm.Normal(
                "y_hat",
                mu=mu,
                sigma=sigma,
                observed=y_data,
                dims=["obs_ind", "treated_units"],
            )

    def _ppc_var_names(self) -> list[str] | None:
        """Restrict posterior-predictive draws to the response-scale nodes."""
        return ["y_hat", "mu"]

    def _ppc_progressbar(self) -> bool:
        """Honor the configured ``progressbar`` sample kwarg."""
        return self.sample_kwargs.get("progressbar", False)

    def _data_setter(self, X: xr.DataArray) -> None:
        """
        Set data for the model for prediction.

        Parameters
        ----------
        X : xarray.DataArray
            Input features with dims ["obs_ind", "coeffs"]. Must have datetime
            coordinates on obs_ind.
        """
        # Prepare time features and get X for PyMC (as xarray or None)
        (
            time_for_trend_pred_vals,
            time_for_seasonality_pred_vals,
            X_for_pymc,  # xarray or None
            num_obs_pred,
        ) = self._prepare_time_and_exog_features(X)

        new_obs_inds = np.arange(num_obs_pred)

        # Create dummy y data with proper shape
        dummy_y = xr.DataArray(
            np.zeros((num_obs_pred, 1)),
            dims=["obs_ind", "treated_units"],
            coords={"obs_ind": new_obs_inds, "treated_units": ["unit_0"]},
        )

        data_to_set = {
            "y": dummy_y,
            "t_trend_data": time_for_trend_pred_vals,
            "t_season_data": time_for_seasonality_pred_vals,
        }
        coords_to_set = {"obs_ind": new_obs_inds}

        # Handle exogenous variables
        if "X" in self.named_vars:
            if X_for_pymc is None and self._exog_var_names:
                raise ValueError(
                    "Model was built with exogenous variables. "
                    "New X data must provide these."
                )
            if X_for_pymc is not None:
                # Use xarray directly
                data_to_set["X"] = X_for_pymc
            else:
                # Model expects X but we have none - create empty xarray
                empty_X = xr.DataArray(
                    np.empty((num_obs_pred, 0)),
                    dims=["obs_ind", "coeffs"],
                    coords={"obs_ind": new_obs_inds, "coeffs": []},
                )
                data_to_set["X"] = empty_X
        elif X_for_pymc is not None:
            warnings.warn(
                "X provided exogenous variables, but the model was not "
                "built with exogenous variables. These will be ignored.",
                UserWarning,
                stacklevel=2,
            )

        with self:
            pm.set_data(data_to_set, coords=coords_to_set)


class StateSpaceTimeSeries(PyMCModel):
    """
    State-space time series model using :class:`pymc-extras.statespace.structural`.

    The model combines a local level/trend component with frequency-domain
    seasonality. When `X` is passed to `fit`, its columns (except the patsy
    `Intercept`, which the level absorbs) enter as exogenous regressors
    through a static-coefficient `Regression` component, and out-of-sample
    predictions use the post-period `X` as the forecast scenario.

    Parameters
    ----------
    level_order : int, optional
        Order of the local level/trend component. Defaults to 2.
    seasonal_length : int, optional
        Seasonal period (e.g., 12 for monthly data with annual seasonality). Defaults to 12.
    trend_component : optional
        Custom state-space trend component. Must be a pymc-extras structural
        component (e.g. `pymc_extras.statespace.structural.LevelTrend`).
        Components with non-default names introduce their own parameter
        names; pass matching entries in `priors`.
    seasonality_component : optional
        Custom state-space seasonal component. Same requirements as
        `trend_component`.
    sample_kwargs : dict, optional
        Kwargs passed to `pm.sample`.
    mode : str, optional
        Pytensor compile mode used when building the state-space model. Defaults
        to None.
    priors : dict, optional
        Dictionary mapping state-space parameter names to
        :class:`pymc_extras.prior.Prior` objects, overriding the defaults in
        `default_priors`. The `P0` covariance is parameterized through its
        diagonal under the key `"P0_diag"`. Dims are resolved from the built
        state-space model, so priors do not need to declare them.
    prior_sample_kwargs : dict, optional
        Kwargs passed to `pm.sample_prior_predictive` when the prior phase
        runs. Defaults to ``{"draws": 500}`` plus the posterior
        ``random_seed`` if ``None``.
    vs_prior_type : {"spike_and_slab", "horseshoe", "normal"}, optional
        Variable selection prior for the exogenous regression coefficients.
        Requires covariates. Takes precedence over a `beta_exog` entry in
        `priors`.
    vs_hyperparams : dict, optional
        Hyperparameters for the variable selection prior. See
        :class:`causalpy.variable_selection_priors.VariableSelectionPrior`.
        The defaults work without hand-tuning on roughly unit-scale data:
        the horseshoe sets its global shrinkage from an expected model size
        of ``min(5, p / 2)`` and the sample size (Piironen & Vehtari, 2017),
        holding the residual scale of that rule at 1, while spike-and-slab
        uses a ``Beta(2, 2)`` inclusion prior (prior inclusion probability
        centered on 0.5). Pass ``expected_model_size`` to center that probability
        on ``expected_model_size / p``; ``pi_concentration`` optionally sets
        its strength (default 4). Pass ``tau0`` in
        ``vs_hyperparams`` when the residuals are not close to unit scale.
        The ``normal`` option is a plain ``Normal(0, 1)`` on each coefficient,
        with no selection. That is much tighter than the ``Normal(0, 50)``
        this class puts on ``beta_exog`` when no selection prior is set, so it
        is not a drop-in stand-in for the default.

    Examples
    --------
    Covariate selection through :class:`causalpy.InterruptedTimeSeries`:
    pass many candidate covariates in the formula and let the model select.

    >>> import numpy as np
    >>> import pandas as pd
    >>> import causalpy as cp
    >>> rng = np.random.default_rng(7)
    >>> n = 60
    >>> dates = pd.date_range(start="2023-01-01", periods=n, freq="D")
    >>> X = rng.normal(size=(n, 3))
    >>> y = 5 + 2.0 * X[:, 0] + rng.normal(0, 0.3, size=n)
    >>> df = pd.DataFrame(
    ...     {"y": y, "x1": X[:, 0], "x2": X[:, 1], "x3": X[:, 2]}, index=dates
    ... )
    >>> model = cp.pymc_models.StateSpaceTimeSeries(
    ...     level_order=1,
    ...     seasonal_length=7,
    ...     sample_kwargs={
    ...         "chains": 1,
    ...         "draws": 10,
    ...         "tune": 10,
    ...         "progressbar": False,
    ...     },
    ...     vs_prior_type="spike_and_slab",
    ... )
    >>> import io
    >>> from contextlib import redirect_stdout
    >>> with redirect_stdout(io.StringIO()):  # silence the model-build table
    ...     result = cp.InterruptedTimeSeries(
    ...         data=df,
    ...         treatment_time=dates[45],
    ...         formula="y ~ 0 + x1 + x2 + x3",
    ...         model=model,
    ...     ).fit()
    >>> inclusion = result.model.get_inclusion_probabilities()
    >>> inclusion.index.tolist()
    ['x1', 'x2', 'x3']
    >>> inclusion.columns.tolist()
    ['prob', 'selected', 'gamma_mean']
    """

    default_priors = {
        "P0_diag": Prior("Gamma", alpha=2, beta=1),
        "initial_level_trend": Prior("Normal", mu=0, sigma=50),
        "params_freq": Prior("Normal", mu=0, sigma=80),
        "sigma_level_trend": Prior("Gamma", alpha=2, beta=5),
        "sigma_freq": Prior("Gamma", alpha=2, beta=1),
        "beta_exog": Prior("Normal", mu=0, sigma=50),
    }

    def __init__(
        self,
        level_order: int = 2,
        seasonal_length: int = 12,
        trend_component: Any | None = None,
        seasonality_component: Any | None = None,
        sample_kwargs: dict[str, Any] | None = None,
        mode: str | None = None,
        priors: dict[str, Prior] | None = None,
        prior_sample_kwargs: dict[str, Any] | None = None,
        vs_prior_type: Literal["spike_and_slab", "horseshoe", "normal"] | None = None,
        vs_hyperparams: dict[str, Any] | None = None,
    ):
        super().__init__(
            sample_kwargs=sample_kwargs,
            priors=priors,
            prior_sample_kwargs=prior_sample_kwargs,
        )

        # Warn that this is experimental
        warnings.warn(
            "StateSpaceTimeSeries is experimental and its API may change in future versions. "
            "Not recommended for production use.",
            FutureWarning,
            stacklevel=2,
        )

        self._custom_trend_component = trend_component
        self._custom_seasonality_component = seasonality_component
        self.level_order = level_order
        self.seasonal_length = seasonal_length
        self.mode = mode
        self._treated_units = ["unit_0"]
        self.ss_mod: Any = None
        self._exog_names: list[str] = []
        self.vs_prior_type = vs_prior_type
        self.vs_hyperparams = vs_hyperparams
        self.vs_prior: VariableSelectionPrior | None = None
        if vs_prior_type is not None:
            # Validates the prior type eagerly
            self.vs_prior = VariableSelectionPrior(vs_prior_type, vs_hyperparams or {})
            if priors and "beta_exog" in priors:
                warnings.warn(
                    "Both vs_prior_type and a beta_exog entry in priors were "
                    "given. The variable selection prior takes precedence for "
                    "beta_exog.",
                    UserWarning,
                    # pm.Model's metaclass calls __init__, so level 2 lands on
                    # pymc/model/core.py rather than on the caller.
                    stacklevel=3,
                )
        self._validate_and_initialize_components()

    def _clone(self, priors: dict[str, Any] | None = None) -> "PyMCModel":
        """Create a fresh, unfitted copy with the same configuration.

        ``priors`` overrides the stored user priors on the copy; omitting it
        preserves them. See :meth:`PyMCModel._clone`.
        """
        return type(self)(
            level_order=self.level_order,
            seasonal_length=self.seasonal_length,
            trend_component=self._custom_trend_component,
            seasonality_component=self._custom_seasonality_component,
            sample_kwargs=dict(self.sample_kwargs),
            prior_sample_kwargs=dict(self.prior_sample_kwargs),
            mode=self.mode,
            priors=self._user_priors if priors is None else priors,
            vs_prior_type=self.vs_prior_type,
            vs_hyperparams=self.vs_hyperparams,
        )

    def _validate_and_initialize_components(self):
        """
        Validate custom components only. Optional dependencies are imported lazily
        when default components are actually needed.
        """
        # Validate custom components. The base class is only needed when the
        # user supplies one, so the import stays out of the default path.
        custom_components = [
            ("trend_component", self._custom_trend_component),
            ("seasonality_component", self._custom_seasonality_component),
        ]
        if any(component is not None for _, component in custom_components):
            try:
                from pymc_extras.statespace.models.structural.core import Component
            except ImportError as err:
                raise ImportError(
                    "Custom components are checked against "
                    "pymc_extras.statespace.models.structural.core.Component, and "
                    "this pymc-extras version does not expose it at that path."
                ) from err

            for label, component in custom_components:
                if component is not None and not isinstance(component, Component):
                    raise ValueError(
                        f"Custom {label} must be a pymc-extras structural state-space "
                        "component (e.g. pymc_extras.statespace.structural.LevelTrend), "
                        f"got {type(component).__name__}."
                    )

        # Initialize components
        self._trend_component = None
        self._seasonality_component = None

    def _get_trend_component(self):
        """Get the trend component, creating default if needed."""
        if self._custom_trend_component is not None:
            return self._custom_trend_component

        # Create default trend component (lazy import of pymc-extras)
        if self._trend_component is None:
            try:
                from pymc_extras.statespace import structural as st
            except ImportError as err:
                raise ImportError(
                    "StateSpaceTimeSeries requires pymc-extras when default trend component is used. "
                    "Install it with `pip install pymc-extras` or `uv add pymc-extras` "
                    "(or `conda/mamba/micromamba install -c conda-forge pymc-extras` for a conda environment)."
                ) from err
            self._trend_component = st.LevelTrend(order=self.level_order)
        return self._trend_component

    def _get_seasonality_component(self):
        """Get the seasonality component, creating default if needed."""
        if self._custom_seasonality_component is not None:
            return self._custom_seasonality_component

        # Create default seasonality component (lazy import of pymc-extras)
        if self._seasonality_component is None:
            try:
                from pymc_extras.statespace import structural as st
            except ImportError as err:
                raise ImportError(
                    "StateSpaceTimeSeries requires pymc-extras when default seasonality component is used. "
                    "Install it with `pip install pymc-extras` or `uv add pymc-extras` "
                    "(or `conda/mamba/micromamba install -c conda-forge pymc-extras` for a conda environment)."
                ) from err
            self._seasonality_component = st.FrequencySeasonality(
                season_length=self.seasonal_length, name="freq"
            )
        return self._seasonality_component

    def _extract_exog_names(self, X: xr.DataArray | None) -> list[str]:
        """Exogenous regressor names from X, excluding the patsy intercept.

        The state-space level absorbs the intercept, so a constant regressor
        would be unidentified.
        """
        if X is None or "coeffs" not in X.coords:
            return []
        names = [str(name) for name in X.coords["coeffs"].values]
        if "Intercept" in names:
            names.remove("Intercept")
            if names:
                warnings.warn(
                    "Dropping the 'Intercept' column from the regressors: the "
                    "state-space level already absorbs it. Use a formula like "
                    "'y ~ 0 + x1' to silence this warning.",
                    UserWarning,
                    stacklevel=2,
                )
        return names

    def _exog_values(self, X: xr.DataArray) -> np.ndarray:
        """Exogenous regressor values from X, in fit-time column order."""
        return X.sel(coeffs=self._exog_names).values

    def build_model(
        self,
        X: xr.DataArray | dict[str, xr.DataArray] | None = None,
        y: xr.DataArray | dict[str, xr.DataArray] | None = None,
        coords: dict[str, Any] | None = None,
    ) -> None:
        """
        Build the PyMC state-space model.

        Parameters
        ----------
        X : xarray.DataArray, optional
            Input features with dims ["obs_ind", "coeffs"]. Columns other than
            the patsy "Intercept" become exogenous regressors. If None or
            empty, the model has trend and seasonality only.
        y : xarray.DataArray
            Target variable with dims ["obs_ind", "treated_units"]. Must have datetime
            coordinates on obs_ind.
        coords : dict, optional
            Coordinates dictionary. Can contain "datetime_index" for backwards compatibility,
            but datetime is preferentially extracted from y.coords['obs_ind'].
        """
        if isinstance(X, dict) or isinstance(y, dict):
            raise TypeError("StateSpaceTimeSeries requires DataArray inputs")
        if y is None:
            raise ValueError(
                "y must be provided for StateSpaceTimeSeries.build_model()"
            )

        if self.free_RVs:
            raise RuntimeError(
                "This StateSpaceTimeSeries instance is already built and cannot be "
                "rebuilt in place, because the variables live on the model itself. "
                "Create a new instance, or call `_clone()` to copy this "
                "configuration, and fit that."
            )

        if "treated_units" not in y.dims:
            raise ValueError(
                "StateSpaceTimeSeries requires a treated_units dimension with exactly "
                "one unit."
            )
        n_treated_units = y.sizes["treated_units"]
        if n_treated_units != 1:
            raise ValueError(
                "StateSpaceTimeSeries supports exactly one treated unit, got "
                f"{n_treated_units}."
            )
        self._treated_units = list(y.get_index("treated_units"))

        # Extract datetime index from y coordinates
        if "obs_ind" not in y.coords:
            raise ValueError("y must have 'obs_ind' coordinate.")

        obs_ind_vals = y.coords["obs_ind"].values
        if len(obs_ind_vals) == 0:
            raise ValueError("y must have at least one observation.")

        # Check if obs_ind contains datetime values
        if isinstance(obs_ind_vals[0], (np.datetime64, pd.Timestamp)):
            datetime_index = pd.DatetimeIndex(obs_ind_vals)
        elif coords is not None and "datetime_index" in coords:
            # Fallback to coords dict for backwards compatibility
            datetime_index = coords["datetime_index"]
            if not isinstance(datetime_index, pd.DatetimeIndex):
                raise ValueError(
                    "coords['datetime_index'] must be a pd.DatetimeIndex if provided."
                )
        else:
            raise ValueError(
                "y.coords['obs_ind'] must contain datetime values or "
                "coords must contain 'datetime_index' (pd.DatetimeIndex)."
            )

        self._train_index = datetime_index

        # Instantiate components and build state-space object
        trend = self._get_trend_component()
        season = self._get_seasonality_component()
        combined = trend + season
        self._exog_names = self._extract_exog_names(X)
        if self.vs_prior is not None and not self._exog_names:
            raise ValueError(
                "vs_prior_type was set but the model has no exogenous "
                "covariates. Pass covariates via X, e.g. with a "
                "'y ~ 0 + x1 + x2' formula."
            )
        if self._exog_names:
            from pymc_extras.statespace import structural as st

            combined += st.Regression(
                name="exog", state_names=self._exog_names, innovations=False
            )
        # `mode` belongs on the state-space model itself; passing it to
        # `build_statespace_graph` is deprecated in pymc-extras.
        self.ss_mod = combined.build(mode=self.mode)

        # Build coordinates for the model
        coordinates = self.ss_mod.coords.copy()
        if coords:
            # Merge with user-provided coords (excluding datetime_index and obs_ind which are handled separately)
            coords_copy = coords.copy()
            coords_copy.pop("datetime_index", None)
            coords_copy.pop(
                "obs_ind", None
            )  # obs_ind handled by state-space model's time dimension
            coordinates.update(coords_copy)

        # Every state-space parameter needs a prior. P0 is parameterized
        # through its diagonal, so its prior is looked up as "P0_diag".
        prior_keys = [
            "P0_diag" if name == "P0" else name for name in self.ss_mod.param_names
        ]
        missing = [key for key in prior_keys if key not in self.priors]
        if missing:
            raise ValueError(
                f"No prior found for state-space parameters: {missing}. "
                "Pass them via the `priors` argument. Custom components "
                "introduce their own parameter names; see `ss_mod.param_info`."
            )

        # Build model
        self.add_coords(coordinates)
        with self:
            # Note for params_freq: keep Normal (not ZeroSumNormal) as default;
            # frequency-state coefficients are unconstrained here; see PR #679
            # for rationale and context.
            for name in self.ss_mod.param_names:
                dims = self.ss_mod.param_info[name]["dims"]
                if name == "P0":
                    # Dims are resolved from the built state-space model, so
                    # copy the Prior and set them on the copy rather than
                    # mutating the shared default_priors entries in place. The
                    # copy keeps options the caller set, such as `centered`
                    # and `transform`.
                    prior = deepcopy(self.priors["P0_diag"])
                    prior.dims = dims[0]
                    P0_diag = prior.create_variable("P0_diag")
                    pm.Deterministic("P0", pt.diag(P0_diag), dims=dims)
                elif name == "beta_exog" and self.vs_prior is not None:
                    self.vs_prior.create_prior(
                        "beta_exog",
                        n_params=len(self._exog_names),
                        dims=dims,
                        X=self._exog_values(X) if X is not None else None,
                    )
                else:
                    prior = deepcopy(self.priors[name])
                    prior.dims = dims
                    prior.create_variable(name)

            # Attach the state-space graph using the observed data
            # Extract values from xarray for pandas DataFrame
            y_values = (
                y.isel(treated_units=0).values
                if "treated_units" in y.dims
                else y.values
            )
            df = pd.DataFrame({"y": y_values.flatten()}, index=datetime_index)
            if self._exog_names and X is not None:
                # The state-space graph looks this variable up by name
                pm.Data("data_exog", self._exog_values(X))
            self.ss_mod.build_statespace_graph(df[["y"]])

    #: The Kalman smoothing/forecast path has no prior equivalent yet; a
    #: prior phase for this backend is tracked as a follow-up (issue #1092).
    supports_prior_predictive = False

    def build(
        self,
        X: xr.DataArray | dict[str, xr.DataArray] | None = None,
        y: xr.DataArray | dict[str, xr.DataArray] | None = None,
        coords: dict[str, Any] | None = None,
    ) -> None:
        """Construct the state-space graph without sampling.

        Merges the effective prior set (defaults -> data-derived -> user) and
        calls :meth:`build_model`. Idempotent by skipping when the graph
        already exists.

        Parameters
        ----------
        X : xarray.DataArray, optional
            Input features with dims ["obs_ind", "coeffs"]. Columns other than
            the patsy "Intercept" become exogenous regressors.
        y : xarray.DataArray
            Target variable with dims ["obs_ind", "treated_units"]. Must have
            datetime coordinates on obs_ind.
        coords : dict, optional
            Can contain "datetime_index" for backwards compatibility.

        Raises
        ------
        RuntimeError
            If the graph exists and the data arrays differ from those it was
            built with.
        """
        fingerprint = _design_fingerprint(X, y)
        if self._built:
            if fingerprint != self._built_input_fingerprint:
                raise RuntimeError(
                    "This model is already built with different inputs. The "
                    "PyMC graph is built exactly once per instance; assign a "
                    "fresh model instance instead of rebuilding."
                )
            return
        if isinstance(X, dict) or isinstance(y, dict):
            raise TypeError("StateSpaceTimeSeries requires DataArray inputs")
        if y is None:
            raise ValueError("y must be provided for StateSpaceTimeSeries.build()")
        coords = {} if coords is None else coords.copy()
        for data in (X, y):
            if isinstance(data, xr.DataArray):
                for dimension in data.dims:
                    coords.setdefault(str(dimension), data.get_index(dimension))

        # Merge the effective priors from scratch, exactly once per graph.
        # Precedence is defaults -> data-derived -> user.
        self.priors = {
            **self.default_priors,
            **self.priors_from_data(X, y),
            **(self._user_priors or {}),
        }
        self.build_model(X, y, coords)
        self._built_input_fingerprint = fingerprint
        self._built = True

    def sample_posterior(self, **kwargs: Any) -> xr.DataTree:
        """Sample the posterior phase and attach Kalman-smoothed predictions.

        Other Parameters
        ----------------
        **kwargs
            Keyword arguments override ``sample_kwargs``.

        Notes
        -----
        After NUTS and posterior predictive sampling, the conditional
        (smoothed) posterior replaces the ``posterior_predictive`` group with
        ``y_hat`` / ``mu`` on CausalPy's canonical dimensions.
        """
        self.require_built()
        resolved = {**self.sample_kwargs, **kwargs}
        with self:
            post = pm.sample(**resolved)
            if post is None:
                raise RuntimeError("pm.sample() returned None")
            if self.idata is None:
                self.idata = post
            else:
                self.idata["posterior"] = post["posterior"]
                if "sample_stats" in post.children:
                    self.idata["sample_stats"] = post["sample_stats"]
            # Explicit assignment instead of extend_inferencedata=True: on a
            # refit the group already exists and PyMC would emit a raw
            # "groups already exist" UserWarning even though overwriting is
            # exactly the intended semantics.
            ppc = pm.sample_posterior_predictive(
                self.idata,
                extend_inferencedata=False,
            )
        self.idata["posterior_predictive"] = ppc["posterior_predictive"]
        self.conditional_idata = self._smooth()
        return self._prepare_idata()

    def fit(
        self,
        X: xr.DataArray | dict[str, xr.DataArray] | None = None,
        y: xr.DataArray | dict[str, xr.DataArray] | None = None,
        coords: dict[str, Any] | None = None,
    ) -> xr.DataTree:
        """Build the graph if needed, then draw smoothed posterior samples.

        The state-space backend does not expose a prior predictive phase; see
        :attr:`supports_prior_predictive`.

        Parameters
        ----------
        X : xarray.DataArray, optional
            Input features with dims ["obs_ind", "coeffs"]. Columns other than
            the patsy "Intercept" become exogenous regressors.
        y : xarray.DataArray
            Target variable with dims ["obs_ind", "treated_units"]. Must have datetime
            coordinates on obs_ind.
        coords : dict, optional
            Coordinates dictionary. Can contain "datetime_index" for backwards compatibility.

        Returns
        -------
        :class:`xarray.DataTree`
            DataTree with parameter draws.
        """
        self.build(X=X, y=y, coords=coords)
        return self.sample_posterior()

    def _prepare_idata(self) -> xr.DataTree:
        """Prepare DataTree with proper dimensions including treated_units."""
        if self.idata is None:
            raise RuntimeError("Model must be fit before smoothing.")

        new_idata = self.idata.copy()
        # Get smoothed posterior and sum over state dimension
        smoothed = self.conditional_idata.isel(observed_state=0).rename(
            {"smoothed_posterior_observed": "y_hat"}
        )
        y_hat_summed = smoothed.y_hat.copy()

        # Rename 'time' to 'obs_ind' to match CausalPy conventions
        if "time" in y_hat_summed.dims:
            y_hat_final = y_hat_summed.rename({"time": "obs_ind"})
        else:
            y_hat_final = y_hat_summed

        # Add treated_units dimension for consistency with other models
        y_hat_with_units = y_hat_final.expand_dims(
            {"treated_units": self._treated_units}
        ).transpose("chain", "draw", "obs_ind", "treated_units")

        new_idata["posterior_predictive"] = xr.Dataset(
            {"y_hat": y_hat_with_units, "mu": y_hat_with_units}
        )

        self.idata = new_idata
        return self.idata

    def _smooth(self) -> xr.Dataset:
        """
        Run the Kalman smoother / conditional posterior sampler.
        Returns an xarray Dataset with 'smoothed_posterior'.
        """
        if self.idata is None:
            raise RuntimeError("Model must be fit before smoothing.")
        conditional_idata = self.ss_mod.sample_conditional_posterior(self.idata)
        return (
            conditional_idata.to_dataset()
            if isinstance(conditional_idata, xr.DataTree)
            else conditional_idata
        )

    def _require_vs_diagnostics(self, what: str) -> tuple[VariableSelectionPrior, Any]:
        """Guard the variable-selection accessors.

        Returns the prior and the fitted idata, raising the same errors both
        accessors documented: ValueError when the model was not configured
        with `vs_prior_type`, RuntimeError when it has not been fit.
        """
        if self.vs_prior is None:
            raise ValueError(
                "Model was not configured with vs_prior_type; there are no "
                f"{what} to report."
            )
        if self.idata is None:
            raise RuntimeError("Model must be fit first.")
        return self.vs_prior, self.idata

    def _label_by_regressor(self, table: pd.DataFrame) -> pd.DataFrame:
        """Index a variable-selection table by regressor name.

        The factory builds these tables from bare arrays, so the rows come
        back positional. They follow the fit-time column order, which is what
        `_exog_names` holds.
        """
        table.index = pd.Index(self._exog_names, name="coeffs")
        return table

    def get_inclusion_probabilities(
        self, param_name: str = "beta_exog"
    ) -> pd.DataFrame:
        """
        Posterior inclusion probabilities of the exogenous regressors.

        Only available when the model was configured with
        `vs_prior_type="spike_and_slab"` and has been fit.

        Interpret the probabilities as a relative ranking of the candidate
        regressors. The `beta_exog` point estimates shrink toward zero
        under this prior (the state-space `P0` lets the regression states
        drift from the parameter), but counterfactual forecasts use the
        smoothed states and are not affected by that attenuation.

        Parameters
        ----------
        param_name : str, optional
            Name of the coefficient parameter. Defaults to "beta_exog".

        Returns
        -------
        :class:`pandas.DataFrame`
            One row per regressor, indexed by regressor name, with columns
            "prob" (inclusion probability), "selected" (probability above
            0.5), and "gamma_mean" (mean of the selection indicator).
        """
        vs_prior, idata = self._require_vs_diagnostics("inclusion probabilities")
        table = vs_prior.get_inclusion_probabilities(idata, param_name)
        return self._label_by_regressor(table)

    def get_shrinkage_factors(self, param_name: str = "beta_exog") -> pd.DataFrame:
        """
        Shrinkage factors of the exogenous regressors.

        Only available when the model was configured with
        `vs_prior_type="horseshoe"` and has been fit.

        Parameters
        ----------
        param_name : str, optional
            Name of the coefficient parameter. Defaults to "beta_exog".

        Returns
        -------
        :class:`pandas.DataFrame`
            One row per regressor, indexed by regressor name, with the
            effective shrinkage applied to its coefficient.
        """
        vs_prior, idata = self._require_vs_diagnostics("shrinkage factors")
        table = vs_prior.get_shrinkage_factors(idata, param_name)
        return self._label_by_regressor(table)

    def _forecast(
        self,
        start: pd.Timestamp,
        periods: int,
        scenario: np.ndarray | None = None,
    ) -> xr.Dataset:
        """
        Forecast future values.
        `start` is the timestamp of the last observed point, and `periods` is the number of steps ahead.
        `scenario` carries the exogenous regressor values for the forecast
        period when the model was fit with covariates.
        Returns an xarray Dataset with 'forecast_observed'.
        """
        if self.idata is None:
            raise RuntimeError("Model must be fit before forecasting.")
        if self.ss_mod is None:
            raise RuntimeError("State space model not initialized")
        forecast = self.ss_mod.forecast(
            self.idata, start=start, periods=periods, scenario=scenario
        )
        return forecast.to_dataset() if isinstance(forecast, xr.DataTree) else forecast

    def predict(
        self,
        X: xr.DataArray | None = None,
        coords: dict[str, Any] | None = None,
        out_of_sample: bool | None = False,
        *,
        group: Literal["prior", "posterior"] = "posterior",
    ) -> xr.DataTree:
        """
        Predict data given input X.

        Parameters
        ----------
        X : xarray.DataArray, optional
            Input features with dims ["obs_ind", "coeffs"]. Must have datetime
            coordinates on obs_ind for out-of-sample predictions, and must
            contain the covariate columns used at fit time when the model was
            fit with exogenous regressors. Not required for in-sample
            predictions.
        coords : dict, optional
            Not used directly, datetime extracted from X coordinates.
        out_of_sample : bool, optional
            If True, forecast future values. If False, return in-sample predictions.
        group : {"prior", "posterior"}, default "posterior"
            Only the posterior is supported; requesting ``"prior"`` raises
            the group-not-sampled error (the Kalman path has no prior
            equivalent).

        Returns
        -------
        :class:`xarray.DataTree`
            Posterior predictive samples with y_hat and mu.
        """
        if group != "posterior":
            raise GroupNotSampledException(
                "No 'prior' draws are available on this backend; the "
                "Kalman-filter path only supports posterior predictions.",
                group="prior",
            )
        if not out_of_sample:
            return self._prepare_idata()
        else:
            # Extract datetime from X coordinates
            if X is None:
                raise ValueError(
                    "X must be provided for out-of-sample predictions with datetime coordinates"
                )
            if not hasattr(X, "coords") or "obs_ind" not in X.coords:
                raise ValueError(
                    "X must have 'obs_ind' coordinate with datetime values for prediction"
                )

            obs_ind_vals = X.coords["obs_ind"].values
            if len(obs_ind_vals) == 0 or not isinstance(
                obs_ind_vals[0], (np.datetime64, pd.Timestamp)
            ):
                raise ValueError("X 'obs_ind' coordinate must contain datetime values")

            idx = pd.DatetimeIndex(obs_ind_vals)
            scenario = None
            if self._exog_names:
                x_names = (
                    [str(name) for name in X.coords["coeffs"].values]
                    if "coeffs" in X.coords
                    else []
                )
                missing = [n for n in self._exog_names if n not in x_names]
                if missing:
                    raise ValueError(
                        f"X is missing exogenous columns used at fit time: {missing}."
                    )
                scenario = self._exog_values(X)
            last = self._train_index[-1]  # start forecasting after the last observed
            forecast_data = self._forecast(
                start=last, periods=len(idx), scenario=scenario
            )
            forecast_copy = forecast_data.copy()

            # Rename 'time' to 'obs_ind' to match CausalPy conventions
            if "time" in forecast_copy.dims:
                forecast_copy = forecast_copy.rename({"time": "obs_ind"})

            # Extract the forecasted observed data and add treated_units dimension
            y_hat = forecast_copy["forecast_observed"].isel(observed_state=0)
            y_hat_with_units = y_hat.expand_dims(
                {"treated_units": self._treated_units}
            ).transpose("chain", "draw", "obs_ind", "treated_units")

            result = xr.DataTree.from_dict(
                {
                    "posterior_predictive": xr.Dataset(
                        {"y_hat": y_hat_with_units, "mu": y_hat_with_units}
                    )
                }
            )

            # Assign coordinates from input X for proper alignment
            if isinstance(X, xr.DataArray) and "obs_ind" in X.coords:
                _assign_group_coords(result, "posterior_predictive", obs_ind=X.obs_ind)

            return result

    def score(
        self,
        X: xr.DataArray | None = None,
        y: xr.DataArray | None = None,
        coords: dict[str, Any] | None = None,
    ) -> pd.Series:
        """
        Score the Bayesian R^2 given inputs X and outputs y.

        Parameters
        ----------
        X : xarray.DataArray, optional
            Input features. In-sample predictions come from the Kalman
            smoother, so X is not used here.
        y : xarray.DataArray
            Target variable with dims ["obs_ind", "treated_units"].
        coords : dict, optional
            Not used, kept for API compatibility.

        Returns
        -------
        :class:`pandas.Series`
            R² score and standard deviation for each treated unit.
        """
        # Use base class implementation - X is accepted but not used by predict()
        return super().score(X, y, coords)


class HierarchicalITS(PyMCModel):
    r"""
    Hierarchical Bayesian interrupted time series model for multi-unit panels
    with unit-specific treatment (launch) times.

    Each unit (e.g. a product) has its own launch time. Per-unit intercepts,
    covariate effects and launch "lift" are partially pooled toward shared
    population-level hyperparameters, which lets sparse units borrow strength
    from well-observed ones and yields a posterior distribution over the
    population lift that can be used to forecast the effect of a *new* unit.

    Four effect parameterizations are supported via the experiment layer:

    - ``"instant"``: a single post-launch level shift per unit,
      ``lift[unit] ~ Normal(mu_lift, sigma_lift)``.
    - ``"event_study"``: per-unit dynamic coefficients ``delta[unit, event_bin]``
      over user-specified post-launch event-time bins (pre-launch is the
      implicit reference).
    - ``"placebo"``: the event-study form extended with pre-launch leads; the
      most negative leads serve as placebos that should be indistinguishable
      from zero if the no-anticipation assumption holds.
    - ``"saturation"``: the post-launch effect follows a Hill (logistic-type)
      saturation curve in event time rather than an instant level shift,
      ``effect(t) = post_t * L[unit] * tau^s / (k[unit]^s + tau^s)`` where
      ``tau = max(t - launch, 0)``. ``L`` (ceiling lift) and ``k``
      (half-saturation time) are hierarchical per-unit (log scale,
      non-centered); the Hill exponent ``s`` is a single shared
      population-level shape parameter. This describes an effect that ramps
      up smoothly after launch and asymptotes, rather than jumping instantly
      to its final size. ``L`` is log-normal and therefore positive: this
      parameterization assumes the launch raises the outcome.

    All hierarchical parameters use a non-centered parametrization.

    Parameters
    ----------
    sample_kwargs : dict, optional
        Kwargs passed to ``pm.sample``.
    priors : dict, optional
        Dictionary of priors for the model. Defaults to ``None``, in which
        case data-adaptive priors from :meth:`priors_from_data` are used.
    prior_sample_kwargs : dict, optional
        Kwargs passed to ``pm.sample_prior_predictive`` when the prior phase
        runs. Defaults to ``{"draws": 500}`` plus the posterior
        ``random_seed``.

    Notes
    -----
    Expected inputs:

    - ``X`` : ``xr.DataArray`` with dims ``["obs_ind", "coeffs"]`` holding the
      standardized covariate design (built by the experiment from a patsy
      formula, *without* an intercept — the hierarchical ``alpha`` plays that
      role).
    - ``y`` : ``xr.DataArray`` with dims ``["obs_ind", "treated_units"]``; the
      single ``treated_units`` entry is retained for API consistency with the
      rest of CausalPy — the per-unit hierarchy is indexed via the ``unit``
      coord instead.
    - ``aux`` (passed to :meth:`fit`/:meth:`predict`) : dict with keys
      ``effect_type``, ``unit_idx`` (int array of length ``n_obs``) and, as
      appropriate, ``F`` (Fourier basis), ``post`` (0/1 indicator, for
      ``"instant"``), ``D`` (one-hot event-bin design) and ``tau_since``
      (event time clipped at 0, for ``"saturation"`` — the counterfactual
      switch zeroes ``tau_since`` directly rather than using a ``post``
      indicator). Optional ``calendar_idx`` (int array mapping each row to a
      position on the shared calendar grid) plus ``calendar_projection``
      (square matrix over that grid) enable the shared calendar-time effect.

    The optional calendar-time effect is a single Gaussian random walk over
    the shared calendar grid, added to every unit's baseline (it is *not*
    switched off in the counterfactual). Its scale prior ``sigma_calendar``
    is the marginal standard deviation of the walk over the whole window.
    The walk is multiplied by ``calendar_projection``, which the experiment
    builds to remove its mean, linear trend and (when seasonality is used)
    Fourier components, so it cannot compete with ``mu_alpha``,
    ``mu_gamma`` or ``beta_season``. With staggered launches it is identified
    at calendar times where some units are still pre-launch.

    See :class:`causalpy.experiments.hierarchical_interrupted_time_series.HierarchicalInterruptedTimeSeries`
    for the user-facing experiment wrapper that assembles ``aux`` from a long
    panel DataFrame.
    """

    #: Posterior variable(s) holding the design-matrix coefficients, read by the
    #: model adapter. The per-unit ``beta`` has an extra ``unit`` dim; the
    #: population-level ``mu_beta`` has the canonical ``("coeffs",)`` shape.
    coefficient_var_names: tuple[str, ...] = ("mu_beta",)

    def __init__(
        self,
        sample_kwargs: dict[str, Any] | None = None,
        priors: dict[str, Any] | None = None,
        prior_sample_kwargs: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            sample_kwargs=sample_kwargs,
            priors=priors,
            prior_sample_kwargs=prior_sample_kwargs,
        )
        self._aux: dict[str, Any] | None = None
        self._pred_aux: dict[str, Any] | None = None

    def set_aux(self, aux: dict[str, Any]) -> None:
        """Register the auxiliary design the graph is built from.

        Must be called before :meth:`build` (the experiment does this from
        its own ``build()``); the graph is built once per instance, so the
        design cannot change afterwards.

        Parameters
        ----------
        aux : dict
            Auxiliary design inputs; see the class docstring.

        Raises
        ------
        RuntimeError
            If the graph has already been built.
        """
        if self._built:
            raise RuntimeError(
                "HierarchicalITS is already built; assign a fresh model "
                "instance to change its design."
            )
        self._aux = aux

    @contextmanager
    def prediction_aux(self, aux: dict[str, Any] | None) -> Iterator[None]:
        """Use ``aux`` as the design for predictions made inside the block.

        Lets callers that go through the model adapter's ``predict()`` (which
        only forwards ``X``) predict under an alternative design, e.g. the
        counterfactual with the effect switched off. ``None`` keeps the
        build-time design.

        Parameters
        ----------
        aux : dict or None
            Auxiliary design inputs for the prediction.
        """
        previous = self._pred_aux
        self._pred_aux = aux
        try:
            yield
        finally:
            self._pred_aux = previous

    def priors_from_data(self, X, y) -> dict[str, Any]:
        """Data-adaptive priors keyed to the scale of ``y``.

        Parameters
        ----------
        X : xarray.DataArray
            Standardized covariate design; unused (priors are keyed only to
            the scale of ``y``), accepted for interface parity.
        y : xarray.DataArray
            Outcome data used to scale the returned priors.

        Returns
        -------
        dict[str, Prior]
            Dictionary of data-adaptive priors keyed by parameter name.
        """
        y_mean = float(np.asarray(y).mean())
        y_std = float(np.asarray(y).std())
        if not np.isfinite(y_std) or y_std == 0.0:
            y_std = 1.0
        return {
            "mu_alpha": Prior("Normal", mu=y_mean, sigma=2 * y_std),
            "sigma_alpha": Prior("HalfNormal", sigma=y_std),
            "mu_gamma": Prior("Normal", mu=0.0, sigma=2 * y_std),
            # X is z-scored but y is not, so covariate and seasonal effects are
            # in raw outcome units per covariate SD / per Fourier unit.
            "mu_beta": Prior("Normal", mu=0.0, sigma=2 * y_std, dims="coeffs"),
            "sigma_beta": Prior("HalfNormal", sigma=y_std, dims="coeffs"),
            "beta_season": Prior("Normal", mu=0.0, sigma=y_std, dims="fourier"),
            "sigma_gamma": Prior("HalfNormal", sigma=y_std),
            "mu_lift": Prior("Normal", mu=0.0, sigma=2 * y_std),
            "sigma_lift": Prior("HalfNormal", sigma=y_std),
            "mu_delta": Prior("Normal", mu=0.0, sigma=2 * y_std, dims="event_bin"),
            "sigma_delta": Prior("HalfNormal", sigma=y_std, dims="event_bin"),
            "mu_rho": Prior("Normal", mu=0.0, sigma=0.5),
            "sigma_rho": Prior("HalfNormal", sigma=0.25),
            "sigma_ar": Prior("HalfNormal", sigma=y_std),
            # Saturation (Hill-curve) effect priors. `mu_logL` is data-adaptive,
            # centering the ceiling lift `L` near the outcome's scale (same
            # spirit as `mu_lift`). `mu_logk`/`s` use fixed, generic defaults
            # on the log/natural scale (like `mu_rho`/`sigma_rho` above) —
            # override via `priors=` if `time_col` isn't in "a handful of
            # periods to ramp up" units (e.g. daily rather than weekly data).
            "mu_logL": Prior("Normal", mu=float(np.log(max(y_std, 1e-3))), sigma=1.5),
            "sigma_logL": Prior("HalfNormal", sigma=1.0),
            "mu_logk": Prior("Normal", mu=float(np.log(5.0)), sigma=1.5),
            "sigma_logk": Prior("HalfNormal", sigma=0.75),
            "s": Prior("Gamma", mu=2.0, sigma=1.5),
            # Marginal scale of the shared calendar-time random walk over the
            # whole window (the per-step innovation is this / sqrt(n_steps)).
            "sigma_calendar": Prior("HalfNormal", sigma=0.5 * y_std),
            "sigma": Prior("HalfNormal", sigma=y_std),
        }

    def fit(  # type: ignore[override]
        self,
        X: xr.DataArray,
        y: xr.DataArray,
        coords: dict[str, Any] | None = None,
        aux: dict[str, Any] | None = None,
    ) -> xr.DataTree:
        """Build (if needed) and sample the hierarchical launch ITS model.

        Eager convenience entry point for direct model users; the experiment
        drives the lifecycle phases itself.

        Parameters
        ----------
        X : xr.DataArray
            Standardized covariate design; see the class docstring.
        y : xr.DataArray
            Outcome data; see the class docstring.
        coords : dict, optional
            Standard PyMCModel coords. Must include a ``unit`` entry (and an
            ``event_bin`` entry for the event-study / placebo variants).
        aux : dict, optional
            Auxiliary design inputs; see the class docstring. Required unless
            already registered with :meth:`set_aux`.
        """
        if aux is not None:
            self.set_aux(aux)
        return super().fit(X, y, coords)

    def build(
        self,
        X: xr.DataArray | dict[str, xr.DataArray],
        y: xr.DataArray | dict[str, xr.DataArray],
        coords: dict[str, Any] | None = None,
    ) -> None:
        """Construct the graph from ``X``, ``y`` and the registered ``aux``.

        Also records every mutable data node (not just ``X`` / ``y``) so the
        sampling phases re-arm the build-time design after predictions have
        pointed the nodes at, e.g., the counterfactual design.

        Parameters
        ----------
        X : xr.DataArray
            Standardized covariate design; see the class docstring.
        y : xr.DataArray
            Outcome data; see the class docstring.
        coords : dict, optional
            Standard PyMCModel coords; see :meth:`fit`.
        """
        if self._aux is None:
            raise RuntimeError(
                "HierarchicalITS needs its auxiliary design before build(); "
                "call set_aux(aux) or fit(..., aux=...)."
            )
        super().build(X, y, coords)
        assert isinstance(X, xr.DataArray)
        self._build_data_nodes = self._data_payload(
            np.asarray(X), self._aux, y=np.asarray(y)
        )

    def build_model(
        self,
        X: xr.DataArray | dict[str, xr.DataArray],
        y: xr.DataArray | dict[str, xr.DataArray],
        coords: dict[str, Any] | None,
    ) -> None:
        """
        Define the hierarchical PyMC model.

        Parameters
        ----------
        X : xr.DataArray
            Standardized covariate design; see the class docstring.
        y : xr.DataArray
            Outcome data; see the class docstring.
        coords : dict or None
            Coordinate names for the model's named dimensions. Must include
            a ``unit`` entry (and an ``event_bin`` entry for the
            event-study / placebo variants).
        """
        if self._aux is None:
            raise RuntimeError(
                "HierarchicalITS.build_model called without aux. "
                "Use .fit(..., aux=...) rather than calling build_model directly."
            )
        if isinstance(X, dict) or isinstance(y, dict):
            raise TypeError("HierarchicalITS does not support mapping inputs")
        aux = self._aux
        effect_type = aux["effect_type"]
        unit_idx_np = np.asarray(aux["unit_idx"], dtype=np.int64)
        F_np = aux.get("F")
        D_np = aux.get("D")
        post_np = aux.get("post")

        X_values = np.asarray(X)
        n_obs, n_coeffs = X_values.shape

        with self:
            if coords is None:
                coords = {}
            coords = dict(coords)
            coords.setdefault("treated_units", ["unit_0"])
            coords.setdefault("obs_ind", np.arange(n_obs))
            if "coeffs" not in coords:
                coords["coeffs"] = [f"x{i}" for i in range(n_coeffs)]
            self.add_coords(coords)

            X_ = pm.Data("X", X_values, dims=["obs_ind", "coeffs"])
            y_ = pm.Data("y", np.asarray(y), dims=["obs_ind", "treated_units"])
            unit_idx_ = pm.Data("unit_idx", unit_idx_np, dims="obs_ind")

            # Hierarchical intercept (non-centered)
            mu_alpha = self.priors["mu_alpha"].create_variable("mu_alpha")
            sigma_alpha = self.priors["sigma_alpha"].create_variable("sigma_alpha")
            z_alpha = pm.Normal("z_alpha", 0.0, 1.0, dims="unit")
            alpha = pm.Deterministic(
                "alpha", mu_alpha + z_alpha * sigma_alpha, dims="unit"
            )

            # Hierarchical per-unit time trend (non-centered)
            time_np = aux.get("time")
            if time_np is not None:
                time_ = pm.Data(
                    "time",
                    np.asarray(time_np, dtype=np.float64),
                    dims="obs_ind",
                )
                mu_gamma = self.priors["mu_gamma"].create_variable("mu_gamma")
                sigma_gamma = self.priors["sigma_gamma"].create_variable("sigma_gamma")
                z_gamma = pm.Normal("z_gamma", 0.0, 1.0, dims="unit")
                gamma = pm.Deterministic(
                    "gamma", mu_gamma + z_gamma * sigma_gamma, dims="unit"
                )
                trend_contrib = gamma[unit_idx_] * time_
            else:
                trend_contrib = pt.zeros(n_obs)

            # Hierarchical per-unit covariate effects (non-centered)
            if n_coeffs > 0:
                mu_beta = self.priors["mu_beta"].create_variable("mu_beta")
                sigma_beta = self.priors["sigma_beta"].create_variable("sigma_beta")
                z_beta = pm.Normal("z_beta", 0.0, 1.0, dims=["unit", "coeffs"])
                beta = pm.Deterministic(
                    "beta",
                    mu_beta[None, :] + z_beta * sigma_beta[None, :],
                    dims=["unit", "coeffs"],
                )
                cov_contrib = pt.sum(X_ * beta[unit_idx_], axis=1)
            else:
                cov_contrib = pt.zeros(n_obs)

            # Shared Fourier seasonality
            if F_np is not None:
                F_ = pm.Data("F", np.asarray(F_np), dims=["obs_ind", "fourier"])
                beta_season = self.priors["beta_season"].create_variable("beta_season")
                season_contrib = pt.dot(F_, beta_season)
            else:
                season_contrib = pt.zeros(n_obs)

            # Optional shared calendar-time effect: one random walk over the
            # calendar grid, projected off the intercept/trend/seasonal span
            calendar_idx_np = aux.get("calendar_idx")
            if calendar_idx_np is not None:
                projection_np = np.asarray(aux["calendar_projection"], dtype=float)
                n_calendar = projection_np.shape[0]
                calendar_idx_ = pm.Data(
                    "calendar_idx",
                    np.asarray(calendar_idx_np, dtype=np.int64),
                    dims="obs_ind",
                )
                sigma_calendar = self.priors["sigma_calendar"].create_variable(
                    "sigma_calendar"
                )
                z_calendar = pm.Normal("z_calendar", 0.0, 1.0, dims="calendar_time")
                walk = pt.cumsum(z_calendar) * sigma_calendar / np.sqrt(n_calendar)
                calendar_effect = pm.Deterministic(
                    "calendar_effect",
                    pt.dot(pt.as_tensor_variable(projection_np), walk),
                    dims="calendar_time",
                )
                calendar_contrib = calendar_effect[calendar_idx_]
            else:
                calendar_contrib = pt.zeros(n_obs)

            # Effect component
            if effect_type == "instant":
                if post_np is None:
                    raise ValueError("effect_type='instant' requires aux['post']")
                post_ = pm.Data(
                    "post", np.asarray(post_np, dtype=np.float64), dims="obs_ind"
                )
                mu_lift = self.priors["mu_lift"].create_variable("mu_lift")
                sigma_lift = self.priors["sigma_lift"].create_variable("sigma_lift")
                z_lift = pm.Normal("z_lift", 0.0, 1.0, dims="unit")
                lift = pm.Deterministic(
                    "lift", mu_lift + z_lift * sigma_lift, dims="unit"
                )
                effect_contrib = lift[unit_idx_] * post_
            elif effect_type in ("event_study", "placebo"):
                if D_np is None:
                    raise ValueError(f"effect_type='{effect_type}' requires aux['D']")
                D_ = pm.Data(
                    "D",
                    np.asarray(D_np, dtype=np.float64),
                    dims=["obs_ind", "event_bin"],
                )
                mu_delta = self.priors["mu_delta"].create_variable("mu_delta")
                sigma_delta = self.priors["sigma_delta"].create_variable("sigma_delta")
                z_delta = pm.Normal("z_delta", 0.0, 1.0, dims=["unit", "event_bin"])
                delta = pm.Deterministic(
                    "delta",
                    mu_delta[None, :] + z_delta * sigma_delta[None, :],
                    dims=["unit", "event_bin"],
                )
                effect_contrib = pt.sum(D_ * delta[unit_idx_], axis=1)
            elif effect_type == "saturation":
                tau_since_np = aux.get("tau_since")
                if tau_since_np is None:
                    raise ValueError(
                        "effect_type='saturation' requires aux['tau_since']"
                    )
                tau_since_ = pm.Data(
                    "tau_since",
                    np.asarray(tau_since_np, dtype=np.float64),
                    dims="obs_ind",
                )

                # Ceiling lift L[unit], hierarchical on the log scale (non-centered)
                mu_logL = self.priors["mu_logL"].create_variable("mu_logL")
                sigma_logL = self.priors["sigma_logL"].create_variable("sigma_logL")
                z_logL = pm.Normal("z_logL", 0.0, 1.0, dims="unit")
                L = pm.Deterministic(
                    "L", pt.exp(mu_logL + z_logL * sigma_logL), dims="unit"
                )

                # Half-saturation time k[unit], hierarchical on the log scale
                mu_logk = self.priors["mu_logk"].create_variable("mu_logk")
                sigma_logk = self.priors["sigma_logk"].create_variable("sigma_logk")
                z_logk = pm.Normal("z_logk", 0.0, 1.0, dims="unit")
                k = pm.Deterministic(
                    "k", pt.exp(mu_logk + z_logk * sigma_logk), dims="unit"
                )

                # Hill exponent s: shared population-level shape parameter
                s = self.priors["s"].create_variable("s")

                # tau_since is already clipped at 0 in `_prepare_data`, so the
                # Hill curve is exactly 0 pre-launch and the counterfactual
                # switch is zeroing tau_since (no separate `post` indicator).
                k_obs = k[unit_idx_]
                hill_curve = tau_since_**s / (k_obs**s + tau_since_**s)
                effect_contrib = L[unit_idx_] * hill_curve
            else:
                raise ValueError(
                    f"Unknown effect_type {effect_type!r}; expected "
                    "'instant', 'event_study', 'placebo' or 'saturation'"
                )

            # Optional hierarchical AR(1) residuals via scan
            within_unit_tidx_np = aux.get("within_unit_tidx")
            n_time_steps = aux.get("n_time_steps")
            if within_unit_tidx_np is not None and n_time_steps is not None:
                within_unit_tidx_ = pm.Data(
                    "within_unit_tidx",
                    np.asarray(within_unit_tidx_np, dtype=np.int64),
                    dims="obs_ind",
                )
                n_units = len(coords.get("unit", []))

                # Hierarchical AR coefficient (non-centered, tanh → stationarity)
                mu_rho = self.priors["mu_rho"].create_variable("mu_rho")
                sigma_rho = self.priors["sigma_rho"].create_variable("sigma_rho")
                z_rho = pm.Normal("z_rho", 0.0, 1.0, dims="unit")
                rho_raw = mu_rho + z_rho * sigma_rho
                rho = pm.Deterministic("rho", pt.tanh(rho_raw), dims="unit")

                # Pre-drawn innovations: (unit, time_step)
                z_ar = pm.Normal("z_ar", 0.0, 1.0, dims=["unit", "time_step"])
                sigma_ar = self.priors["sigma_ar"].create_variable("sigma_ar")

                def ar_step(z_t, prev, rho_vec):
                    """One AR(1) step: prev * rho + innovation."""
                    return rho_vec * prev + z_t

                # Scan along time axis, vectorised across units
                # z_ar.T is (time_step, unit); scan iterates over axis 0
                ar_resid_matrix = pytensor.scan(
                    fn=ar_step,
                    sequences=[z_ar.T],
                    outputs_info=[pt.zeros(n_units)],
                    non_sequences=[rho],
                    n_steps=n_time_steps,
                    return_updates=False,
                )
                # ar_resid_matrix: (time_step, unit)
                ar_contrib = sigma_ar * ar_resid_matrix[within_unit_tidx_, unit_idx_]
            else:
                ar_contrib = pt.zeros(n_obs)

            mu_row = (
                alpha[unit_idx_]
                + trend_contrib
                + cov_contrib
                + season_contrib
                + calendar_contrib
                + effect_contrib
                + ar_contrib
            )
            mu = pm.Deterministic(
                "mu", mu_row[:, None], dims=["obs_ind", "treated_units"]
            )
            sigma = self.priors["sigma"].create_variable("sigma")
            pm.Normal(
                "y_hat",
                mu=mu,
                sigma=sigma,
                observed=y_,
                dims=["obs_ind", "treated_units"],
            )

    #: Optional data nodes: name -> (aux key, dtype).
    _AUX_DATA_NODES: dict[str, tuple[str, Any]] = {
        "time": ("time", np.float64),
        "F": ("F", np.float64),
        "post": ("post", np.float64),
        "D": ("D", np.float64),
        "tau_since": ("tau_since", np.float64),
        "within_unit_tidx": ("within_unit_tidx", np.int64),
        "calendar_idx": ("calendar_idx", np.int64),
    }

    def _data_payload(
        self, X: np.ndarray, aux: dict[str, Any], *, y: np.ndarray | None = None
    ) -> dict[str, np.ndarray]:
        """Values for every mutable data node of the built graph.

        ``y`` defaults to a zero placeholder, as needed for forward sampling.
        """
        n = X.shape[0]
        named = set(self.named_vars)
        payload: dict[str, np.ndarray] = {
            "X": np.asarray(X),
            "y": np.zeros((n, 1)) if y is None else np.asarray(y),
            "unit_idx": np.asarray(aux["unit_idx"], dtype=np.int64),
        }
        for node, (key, dtype) in self._AUX_DATA_NODES.items():
            if node not in named:
                continue
            value = aux.get(key)
            if value is None:
                raise ValueError(
                    f"Model has data node {node!r} but aux[{key!r}] is missing"
                )
            payload[node] = np.asarray(value, dtype=dtype)
        return payload

    def _data_setter(self, X: xr.DataArray) -> None:
        aux = self._pred_aux if self._pred_aux is not None else self._aux
        if aux is None:
            raise RuntimeError("HierarchicalITS has no aux data set")
        payload = self._data_payload(np.asarray(X), aux)
        with self:
            pm.set_data(payload, coords={"obs_ind": np.arange(X.shape[0])})

    def predict(
        self,
        X: xr.DataArray,
        coords: dict[str, Any] | None = None,
        out_of_sample: bool | None = False,
        *,
        group: Literal["prior", "posterior"] = "posterior",
        aux: dict[str, Any] | None = None,
    ) -> xr.DataTree:
        """Forward-sample ``mu`` / ``y_hat`` under the supplied ``aux`` design.

        Parameters
        ----------
        X : xr.DataArray
            Standardized covariate design; see the class docstring.
        coords : dict, optional
            Coordinate names for named dimensions. Forwarded to the base
            implementation.
        out_of_sample : bool, optional
            Marker for out-of-sample prediction. Forwarded to the base
            implementation, which does not act on it.
        group : {"prior", "posterior"}, default "posterior"
            Draw group to condition forward sampling on.
        aux : dict, optional
            Auxiliary design inputs for the prediction (e.g. the
            counterfactual with the effect switched off). ``None`` uses the
            design set by an enclosing :meth:`prediction_aux` block, else the
            build-time design.
        """
        if aux is None:
            return super().predict(
                X, coords=coords, out_of_sample=out_of_sample, group=group
            )
        with self.prediction_aux(aux):
            return super().predict(
                X, coords=coords, out_of_sample=out_of_sample, group=group
            )
