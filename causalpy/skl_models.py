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
"""Custom scikit-learn models for causal inference."""

import numpy as np
from scipy.optimize import minimize
from sklearn.base import RegressorMixin
from sklearn.linear_model._base import LinearModel


class ScikitLearnAdaptor:
    """Base class for scikit-learn models that can be used for causal inference."""

    coef_: np.ndarray

    def get_coeffs(self) -> np.ndarray:
        """Get the coefficients of the model as a numpy array."""
        return np.squeeze(self.coef_)


class WeightedProportion(ScikitLearnAdaptor, LinearModel, RegressorMixin):
    """Weighted proportion model for causal inference.

    Used for synthetic control methods, for example.
    """

    def loss(self, W: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
        """Compute root mean squared loss with data X, weights W, and predictor y.

        Parameters
        ----------
        W : numpy.ndarray
            Convex combination weights.
        X : numpy.ndarray
            Donor matrix.
        y : numpy.ndarray
            Treated unit outcomes in the pre-treatment period.
        """
        weights = np.ravel(W)
        prediction = np.ravel(np.dot(X, weights))
        outcome = np.ravel(y)
        residual = outcome - prediction
        # Scale before squaring so a finite RMSE survives very small or large units.
        scale = np.max(np.abs(residual))
        if scale == 0:
            return 0.0
        return scale * np.sqrt(np.mean((residual / scale) ** 2))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "WeightedProportion":
        """Fit model on data X with predictor y.

        Parameters
        ----------
        X : numpy.ndarray
            Donor matrix.
        y : numpy.ndarray
            Treated unit outcomes in the pre-treatment period.

        Raises
        ------
        RuntimeError
            If the constrained optimizer fails to converge.
        """
        # Since weights sum to one, (X - y[:, None]) @ w equals X @ w - y. Scaling these differences keeps the solver tolerance independent of the panel's units and shared baseline.
        differences = np.asarray(X, dtype=float) - np.ravel(y)[:, None]
        n, donors = differences.shape
        scale = np.max(np.abs(differences))
        if scale > 0:
            differences /= scale

        def objective(weights: np.ndarray) -> tuple[float, np.ndarray]:
            """Return scaled RMSE and a subgradient, choosing zero at an exact fit.

            Parameters
            ----------
            weights : numpy.ndarray
                Candidate donor weights.
            """
            residual = differences @ weights
            rmse = np.sqrt(np.mean(residual**2))
            if rmse == 0:
                return 0.0, np.zeros_like(weights)
            return rmse, differences.T @ residual / (n * rmse)

        result = minimize(
            objective,
            np.full(donors, 1 / donors),
            method="SLSQP",
            jac=True,
            constraints={
                "type": "eq",
                "fun": lambda w: w.sum() - 1,
                "jac": np.ones_like,
            },
            bounds=[(0.0, 1.0)] * donors,
            options={"ftol": 1e-14, "maxiter": 1000},
        )
        if not result.success:
            raise RuntimeError(
                f"WeightedProportion optimization failed: {result.message}"
            )
        self.coef_ = np.atleast_2d(result.x)
        self.mse = self.loss(W=self.coef_, X=X, y=y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict results for data X.

        Parameters
        ----------
        X : numpy.ndarray
            Donor matrix to predict from.
        """
        return np.dot(X, self.coef_.T)


def create_causalpy_compatible_class(
    estimator: type[RegressorMixin],
) -> type[RegressorMixin]:
    """This function takes a scikit-learn estimator and returns a new class that is
    compatible with CausalPy.

    Parameters
    ----------
    estimator : type[RegressorMixin]
        A scikit-learn estimator class to augment.
    """
    _add_mixin_methods(estimator, ScikitLearnAdaptor)
    return estimator


def _add_mixin_methods(
    model_instance: RegressorMixin, mixin_class: type
) -> RegressorMixin:
    """Utility function to bind mixin methods to an existing model instance."""
    for attr_name in dir(mixin_class):
        attr = getattr(mixin_class, attr_name)
        if callable(attr) and not attr_name.startswith("__"):
            # Bind the method to the instance
            method = attr.__get__(model_instance, model_instance.__class__)
            setattr(model_instance, attr_name, method)
    return model_instance
