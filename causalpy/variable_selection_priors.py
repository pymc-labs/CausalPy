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
"""
Generic variable selection priors for PyMC models using pymc-extras Prior class.

This module provides reusable prior specifications that can be applied to any
PyMC model with coefficient vectors (beta parameters). Supports spike-and-slab
and horseshoe priors for automatic variable selection and shrinkage, built on
top of the pymc-extras Prior infrastructure.
"""

from typing import Any

import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
from pymc_extras.prior import Prior


def _relaxed_bernoulli_transform(
    p: float | pt.TensorVariable, temperature: float = 0.1
):
    """
    Transform function for relaxed (continuous) Bernoulli distribution.

    This provides a continuous approximation to a Bernoulli distribution,
    useful for gradient-based inference. As temperature → 0, this approaches
    a true binary distribution.

    Parameters
    ----------
    p : float or PyMC variable
        Probability parameter.
    temperature : float, default=0.1
        Temperature parameter (lower = more binary).

    Returns
    -------
    function
        Transform function that takes uniform random variable.
    """

    def transform(u):
        logit_p = pt.log(p) - pt.log(1 - p)
        return pm.math.sigmoid((logit_p + pt.log(u) - pt.log(1 - u)) / temperature)

    return transform


class SpikeAndSlabPrior:
    r"""
    Spike-and-slab prior using pymc-extras Prior class.

    Creates a mixture prior with a point mass at zero (spike) and a diffuse
    normal distribution (slab), implemented as:

    .. math::
        \beta_{j} = \gamma_{j} \cdot \beta_{j}^{\text{raw}} \\
        \beta_{j}^{\text{raw}} \sim \mathcal{N}(0, \sigma_{\text{slab}}^{2}), \qquad
        \gamma_{j} \in [0,1].

    Parameters
    ----------
    pi_alpha : float, default=2
        Beta prior alpha for selection probability
    pi_beta : float, default=2
        Beta prior beta for selection probability
    slab_sigma : float, default=2
        Standard deviation of slab (non-zero) component
    temperature : float, default=0.1
        Relaxation parameter for binary approximation (lower = more binary)
    dims : str or tuple, optional
        Dimension names for the coefficient vector

    Examples
    --------
    >>> import pymc as pm
    >>> from causalpy.variable_selection_priors import SpikeAndSlabPrior
    >>> spike_slab = SpikeAndSlabPrior(dims="features")
    >>> coords = {"features": ["a", "b", "c", "d", "e"]}
    >>> with pm.Model(coords=coords) as model:
    ...     beta = spike_slab.create_variable("beta")
    """

    def __init__(
        self,
        pi_alpha: float = 2,
        pi_beta: float = 2,
        slab_sigma: float = 2,
        temperature: float = 0.1,
        dims: str | tuple | None = None,
    ):
        self.pi_alpha = pi_alpha
        self.pi_beta = pi_beta
        self.slab_sigma = slab_sigma
        self.temperature = temperature
        self.dims = dims if isinstance(dims, tuple) or dims is None else (dims,)

    def create_variable(self, name: str) -> pm.Deterministic:
        """
        Create spike-and-slab variable.

        Parameters
        ----------
        name : str
            Name for the coefficient vector

        Returns
        -------
        :func:`pymc.Deterministic <pymc.model.core.Deterministic>`
            Coefficient vector with spike-and-slab prior
        """
        # Selection probability using Prior class
        pi_prior = Prior("Beta", alpha=self.pi_alpha, beta=self.pi_beta)
        pi = pi_prior.create_variable(f"pi_{name}")

        # Raw coefficients (slab component) using Prior class
        slab_prior = Prior("Normal", mu=0, sigma=self.slab_sigma, dims=self.dims)
        beta_raw = slab_prior.create_variable(f"{name}_raw")

        # Selection indicators using relaxed Bernoulli
        # We use Uniform and transform it
        u = pm.Uniform(f"gamma_{name}_u", 0, 1, dims=self.dims)
        transform_fn = _relaxed_bernoulli_transform(pi, self.temperature)
        gamma = pm.Deterministic(f"gamma_{name}", transform_fn(u), dims=self.dims)

        # Actual coefficients
        return pm.Deterministic(name, gamma * beta_raw, dims=self.dims)


class HorseshoePrior:
    r"""
    Regularized horseshoe prior using pymc-extras Prior class.

    Provides continuous shrinkage with heavy tails, allowing strong signals
    to escape shrinkage while weak signals are dampened:

    .. math::
        \beta_{j} & =  \tau \cdot \lambda_{j} \cdot \beta_{j}^{raw}  \\
        \lambda_{j} & = \sqrt{ \dfrac{c^{2}\lambda_{j}^{2}}{c^{2} + \tau^{2}\lambda_{j}^{2}} }

    Parameters
    ----------
    tau0 : float, optional
        Global shrinkage parameter. If None, computed from data.
    nu : float, default=3
        Degrees of freedom for half-t prior on tau
    c2_alpha : float, default=2
        InverseGamma alpha for regularization parameter
    c2_beta : float, default=2
        InverseGamma beta for regularization parameter
    dims : str or tuple, optional
        Dimension names for the coefficient vector

    Examples
    --------
    >>> import pymc as pm
    >>> from causalpy.variable_selection_priors import HorseshoePrior
    >>> horseshoe = HorseshoePrior(dims="features")
    >>> coords = {"features": ["a", "b", "c", "d", "e"]}
    >>> with pm.Model(coords=coords) as model:
    ...     beta = horseshoe.create_variable("beta")
    """

    def __init__(
        self,
        tau0: float | None = None,
        nu: float = 3,
        c2_alpha: float = 2,
        c2_beta: float = 2,
        dims: str | tuple | None = None,
    ):
        self.tau0 = tau0
        self.nu = nu
        self.c2_alpha = c2_alpha
        self.c2_beta = c2_beta
        self.dims = dims if isinstance(dims, tuple) or dims is None else (dims,)

    def create_variable(self, name: str) -> pm.Deterministic:
        """
        Create horseshoe variable.

        Parameters
        ----------
        name : str
            Name for the coefficient vector

        Returns
        -------
        :func:`pymc.Deterministic <pymc.model.core.Deterministic>`
            Coefficient vector with horseshoe prior
        """
        # Global shrinkage using Prior class
        tau_prior = Prior("HalfStudentT", nu=self.nu, sigma=self.tau0 or 1.0)
        tau = tau_prior.create_variable(f"tau_{name}")

        # Local shrinkage parameters using Prior class
        lambda_prior = Prior("HalfCauchy", beta=1.0, dims=self.dims)
        lambda_ = lambda_prior.create_variable(f"lambda_{name}")

        # Regularization parameter using Prior class
        c2_prior = Prior("InverseGamma", alpha=self.c2_alpha, beta=self.c2_beta)
        c2 = c2_prior.create_variable(f"c2_{name}")

        # Regularized local shrinkage
        lambda_tilde = pm.Deterministic(
            f"lambda_tilde_{name}",
            pm.math.sqrt(c2 * lambda_**2 / (c2 + tau**2 * lambda_**2)),
            dims=self.dims,
        )

        # Raw coefficients using Prior class
        raw_prior = Prior("Normal", mu=0, sigma=1, dims=self.dims)
        beta_raw = raw_prior.create_variable(f"{name}_raw")

        # Actual coefficients
        return pm.Deterministic(name, beta_raw * lambda_tilde * tau, dims=self.dims)


class VariableSelectionPrior:
    """
    Factory for creating variable selection priors on coefficient vectors.

    This class provides a unified interface for different types of variable
    selection priors that can be applied to any beta coefficient in a PyMC model.
    Built on top of pymc-extras Prior class for consistency and interoperability.

    Supported prior types:

    - 'spike_and_slab': Mixture prior with near-zero spike and diffuse slab
    - 'horseshoe': Continuous shrinkage with adaptive regularization
    - 'normal': Standard normal prior (no selection, for comparison)

    Parameters
    ----------
    prior_type : str
        Type of prior: 'spike_and_slab', 'horseshoe', or 'normal'
    hyperparams : dict, optional
        Hyperparameters specific to the chosen prior type. If None, defaults are used.

        For 'spike_and_slab':

            - pi_alpha: float (default=2) - Beta prior alpha for selection probability
            - pi_beta: float (default=2) - Beta prior beta for selection probability
            - expected_model_size: float, optional - Prior expected number of
              coefficients whose relaxed inclusion indicator satisfies
              ``gamma > 0.5``, equal to ``n_params * E[pi]``. The relaxed
              indicators do not make coefficients exactly zero. Cannot be combined with ``pi_alpha`` or ``pi_beta`` at either
              the instance or call level; validation uses the merged configuration.
            - pi_concentration: float, optional - Beta prior concentration used
              with ``expected_model_size`` (default=4, matching the strength of
              the existing ``Beta(2, 2)`` prior). Requires ``expected_model_size``.
            - slab_sigma: float (default=2) - SD of slab (non-zero) component
            - temperature: float (default=0.1) - Relaxation parameter for binary approximation

        For 'horseshoe':

            - tau0: float (default=None) - Global shrinkage, auto-computed if None
            - nu: float (default=3) - Degrees of freedom for half-t prior on tau
            - c2_alpha: float (default=2) - InverseGamma alpha for regularization
            - c2_beta: float (default=2) - InverseGamma beta for regularization

        For 'normal':

            - mu: float or array (default=0) - Prior mean
            - sigma: float or array (default=1) - Prior SD

    Examples
    --------
    >>> import pymc as pm
    >>> from causalpy.variable_selection_priors import VariableSelectionPrior
    >>> # Create spike-and-slab prior
    >>> vs_prior = VariableSelectionPrior("spike_and_slab")
    >>> coords = {"features": ["a", "b", "c", "d", "e"]}
    >>> with pm.Model(coords=coords) as model:
    ...     # Create coefficients with variable selection
    ...     beta = vs_prior.create_prior(name="beta", n_params=5, dims="features")
    """

    def __init__(self, prior_type: str, hyperparams: dict[str, Any] | None = None):
        """Initialize the variable selection prior factory."""
        self.prior_type = prior_type.lower()
        self.hyperparams = hyperparams or {}

        if self.prior_type not in ["spike_and_slab", "horseshoe", "normal"]:
            raise ValueError(
                f"Unknown prior_type: {prior_type}. "
                "Must be 'spike_and_slab', 'horseshoe', or 'normal'"
            )

        # Will be set when create_prior is called
        self._prior_instance = None

    def _get_default_hyperparams(
        self, n_params: int, X: np.ndarray | None = None
    ) -> dict[str, Any]:
        """
        Get default hyperparameters for the chosen prior type.

        Parameters
        ----------
        n_params : int
            Number of parameters (dimension of beta vector)
        X : array-like, optional
            Design matrix for computing data-adaptive defaults (horseshoe only)

        Returns
        -------
        dict
            Default hyperparameters
        """
        if self.prior_type == "spike_and_slab":
            return {
                "pi_alpha": 2,
                "pi_beta": 2,
                "slab_sigma": 2,
                "temperature": 0.1,
            }

        elif self.prior_type == "horseshoe":
            # Compute tau0 using rule of thumb from Piironen & Vehtari (2017)
            if X is not None:
                p = n_params
                p0 = min(5.0, p / 2)  # Expected number of nonzero coefficients
                sigma_est = 1.0
                n = X.shape[0]
                tau0 = (p0 / (p - p0)) * (sigma_est / np.sqrt(n))
            else:
                # Fallback if no data provided
                tau0 = 1.0 / np.sqrt(n_params)

            return {
                "tau0": tau0,
                "nu": 3,
                "c2_alpha": 2,
                "c2_beta": 2,
            }

        else:  # normal
            return {
                "mu": 0,
                "sigma": 1,
            }

    def _resolve_spike_and_slab_hyperparams(
        self,
        n_params: int,
        call_hyperparams: dict[str, Any],
        merged_hyperparams: dict[str, Any],
    ) -> dict[str, Any]:
        """Resolve the expected-size convenience without hiding user intent."""
        instance_keys = set(self.hyperparams)
        call_keys = set(call_hyperparams)
        user_keys = instance_keys | call_keys
        convenience_keys = {"expected_model_size", "pi_concentration"}
        supplied_convenience_keys = user_keys & convenience_keys

        if not supplied_convenience_keys:
            return merged_hyperparams

        if "expected_model_size" not in supplied_convenience_keys:
            raise ValueError("pi_concentration requires expected_model_size")

        if user_keys & {"pi_alpha", "pi_beta"}:
            raise ValueError(
                "expected_model_size and pi_concentration cannot be combined "
                "with pi_alpha or pi_beta at either the instance or call level"
            )

        expected_model_size = call_hyperparams.get(
            "expected_model_size", self.hyperparams.get("expected_model_size")
        )
        pi_concentration = call_hyperparams.get(
            "pi_concentration", self.hyperparams.get("pi_concentration", 4)
        )

        numeric_types = (int, float, np.integer, np.floating)
        if isinstance(expected_model_size, bool) or not isinstance(
            expected_model_size, numeric_types
        ):
            raise ValueError("expected_model_size must be a finite numeric value")
        if not np.isfinite(expected_model_size):
            raise ValueError("expected_model_size must be a finite numeric value")
        if not 0 < expected_model_size < n_params:
            raise ValueError(
                "expected_model_size must be greater than 0 and less than n_params"
            )

        if isinstance(pi_concentration, bool) or not isinstance(
            pi_concentration, numeric_types
        ):
            raise ValueError("pi_concentration must be a positive finite numeric value")
        if not np.isfinite(pi_concentration) or pi_concentration <= 0:
            raise ValueError("pi_concentration must be a positive finite numeric value")

        inclusion_probability = expected_model_size / n_params
        merged_hyperparams["pi_alpha"] = inclusion_probability * pi_concentration
        merged_hyperparams["pi_beta"] = (1 - inclusion_probability) * pi_concentration
        return merged_hyperparams

    def create_prior(
        self,
        name: str,
        n_params: int,
        dims: str | tuple | None = None,
        X: np.ndarray | None = None,
        hyperparams: dict[str, Any] | None = None,
    ) -> pm.Deterministic:
        """
        Create the specified prior on a coefficient vector.

        This is the main method to use. It creates the appropriate prior type
        based on the configuration and returns the PyMC variable.

        Parameters
        ----------
        name : str
            Name for the coefficient vector (e.g., 'beta', 'b', 'coef')
        n_params : int
            Number of parameters (length of coefficient vector)
        dims : str or tuple, optional
            Dimension name(s) for the coefficient vector
        X : array-like, optional
            Design matrix for computing data-adaptive hyperparameters
            (used only for horseshoe priors)
        hyperparams : dict, optional
            Override default hyperparameters for this specific prior instance

            For spike-and-slab priors, ``expected_model_size`` optionally uses
            ``pi_concentration`` (default 4, the strength of ``Beta(2, 2)``).
            Instance and call values are merged before validation: ``pi_alpha``
            or ``pi_beta`` at either level conflicts with ``expected_model_size``
            at either level, even when the call is intended as an override.
            ``expected_model_size``
            is the prior expected number of coefficients whose relaxed inclusion
            indicator satisfies ``gamma > 0.5``, equal to
            ``n_params * E[pi]``. The concentration controls the strength of the
            Beta prior on ``pi``. Shape parameters at or below one produce a
            boundary-heavy prior and may be intentional. The relaxed indicator
            obeys ``P(gamma > 0.5 | pi) = pi`` exactly; its continuous mean still
            depends on the relaxation temperature, and it does not make
            coefficients exactly zero. This is not a hard selected-variable
            count or posterior guarantee.

        Returns
        -------
        PyMC variable
            The coefficient vector with the specified prior

        Examples
        --------
        >>> import pymc as pm
        >>> import pandas as pd
        >>> from causalpy.variable_selection_priors import VariableSelectionPrior
        >>> vs_prior = VariableSelectionPrior("spike_and_slab")
        >>> coords = {"features": ["a", "b", "c", "d", "e"]}
        >>> with pm.Model(coords=coords) as model:
        ...     beta = vs_prior.create_prior("beta", n_params=4, dims="features")
        """
        # Merge instance and call-specific hyperparameters
        default_hp = self._get_default_hyperparams(n_params, X)
        merged_hp = {**default_hp, **self.hyperparams}
        call_hyperparams = hyperparams or {}
        if call_hyperparams:
            merged_hp.update(call_hyperparams)
        if self.prior_type == "spike_and_slab":
            merged_hp = self._resolve_spike_and_slab_hyperparams(
                n_params, call_hyperparams, merged_hp
            )

        # Normalize dims
        if isinstance(dims, str):
            dims = (dims,)

        # Create the appropriate prior
        if self.prior_type == "spike_and_slab":
            self._prior_instance = SpikeAndSlabPrior(
                pi_alpha=merged_hp["pi_alpha"],
                pi_beta=merged_hp["pi_beta"],
                slab_sigma=merged_hp["slab_sigma"],
                temperature=merged_hp["temperature"],
                dims=dims,
            )  # type: ignore[assignment]
            return self._prior_instance.create_variable(name)  # type: ignore[attr-defined]

        elif self.prior_type == "horseshoe":
            self._prior_instance = HorseshoePrior(
                tau0=merged_hp["tau0"],
                nu=merged_hp["nu"],
                c2_alpha=merged_hp["c2_alpha"],
                c2_beta=merged_hp["c2_beta"],
                dims=dims,
            )  # type: ignore[assignment]
            return self._prior_instance.create_variable(name)  # type: ignore[attr-defined]

        else:  # normal
            # Use Prior class directly for normal
            normal_prior = Prior(
                "Normal", mu=merged_hp["mu"], sigma=merged_hp["sigma"], dims=dims
            )
            return normal_prior.create_variable(name)

    def get_inclusion_probabilities(
        self, idata, param_name: str, threshold: float = 0.5
    ) -> pd.DataFrame:
        """
        Extract variable inclusion probabilities from fitted model.

        Only applicable for spike-and-slab priors. Returns the posterior
        probability that each coefficient is "selected" (non-zero).

        Parameters
        ----------
        idata : xarray.DataTree
            Fitted model data tree
        param_name : str
            Name of the coefficient parameter (must match name in create_prior)
        threshold : float, default=0.5
            Threshold for considering a variable "selected"

        Returns
        -------
        dict
            Dictionary with keys:

            - 'probabilities': Array of inclusion probabilities per coefficient
            - 'selected': Boolean array indicating which are selected
            - 'gamma_mean': Mean of gamma (indicator) variables

        Raises
        ------
        ValueError
            If prior_type is not 'spike_and_slab' or gamma variables not found

        """
        if self.prior_type != "spike_and_slab":
            raise ValueError(
                "Inclusion probabilities only available for 'spike_and_slab' priors"
            )

        gamma_name = f"gamma_{param_name}"

        if gamma_name not in idata.posterior:
            raise ValueError(
                f"Could not find '{gamma_name}' in posterior. "
                f"Make sure you used the correct parameter name."
            )

        import arviz as az

        # Extract gamma values
        gamma = az.extract(idata, group="posterior", var_names=gamma_name)
        probabilities = (gamma > threshold).mean(dim="sample")
        gamma_mean = gamma.mean(dim="sample")

        return pd.DataFrame(
            {
                "prob": np.asarray(probabilities).reshape(-1),
                "selected": np.asarray(probabilities > threshold).reshape(-1),
                "gamma_mean": np.asarray(gamma_mean).reshape(-1),
            }
        )

    def get_shrinkage_factors(self, idata, param_name: str) -> pd.DataFrame:
        """
        Extract shrinkage factors from horseshoe prior.

        Only applicable for horseshoe priors. Returns the effective shrinkage
        applied to each coefficient: κ_j = τ · λ̃_j

        Parameters
        ----------
        idata : xarray.DataTree
            Fitted model data tree
        param_name : str
            Name of the coefficient parameter

        Returns
        -------
        dict
            Dictionary with keys:

            - 'shrinkage_factors': Array of shrinkage factors per coefficient
            - 'tau': Global shrinkage parameter
            - 'lambda_tilde': Regularized local shrinkage parameters

        Raises
        ------
        ValueError
            If prior_type is not 'horseshoe' or required variables not found

        """
        if self.prior_type != "horseshoe":
            raise ValueError("Shrinkage factors only available for 'horseshoe' priors")

        import arviz as az

        tau_name = f"tau_{param_name}"
        lambda_tilde_name = f"lambda_tilde_{param_name}"

        if tau_name not in idata.posterior:
            raise ValueError(f"Could not find '{tau_name}' in posterior")
        if lambda_tilde_name not in idata.posterior:
            raise ValueError(f"Could not find '{lambda_tilde_name}' in posterior")

        tau = az.extract(idata, group="posterior", var_names=tau_name)
        lambda_tilde = az.extract(idata, group="posterior", var_names=lambda_tilde_name)
        shrinkage_factor = (tau * lambda_tilde).mean(dim="sample")
        lambda_tilde_mean = lambda_tilde.mean(dim="sample")

        return pd.DataFrame(
            {
                "shrinkage_factor": np.asarray(shrinkage_factor).reshape(-1),
                "lambda_tilde": np.asarray(lambda_tilde_mean).reshape(-1),
                "tau": float(tau.mean()),
            }
        )


def create_variable_selection_prior(
    prior_type: str,
    name: str,
    n_params: int,
    dims: str | tuple | None = None,
    X: np.ndarray | None = None,
    hyperparams: dict[str, Any] | None = None,
) -> pm.Deterministic:
    """
    Convenience function to create a variable selection prior in one call.

    This is a shorthand for creating a VariableSelectionPrior instance and
    calling create_prior() in one step.

    Parameters
    ----------
    prior_type : str
        Type of prior: 'spike_and_slab', 'horseshoe', or 'normal'
    name : str
        Name for the coefficient vector
    n_params : int
        Number of parameters
    dims : str or tuple, optional
        Dimension name(s)
    X : array-like, optional
        Design matrix for data-adaptive hyperparameters
    hyperparams : dict, optional
        Custom hyperparameters

    Returns
    -------
    PyMC variable
        The coefficient vector with specified prior

    """
    vs_prior = VariableSelectionPrior(prior_type, hyperparams)
    return vs_prior.create_prior(name, n_params, dims, X)
