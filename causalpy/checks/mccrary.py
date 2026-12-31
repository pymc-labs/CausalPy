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
McCrary density test for Regression Discontinuity designs.

Tests for manipulation of the running variable at the threshold by
checking whether there is a discontinuity in the density.  A
significant density discontinuity suggests that units may have been
able to manipulate their value of the running variable to sort into
(or out of) treatment.

Uses a simple histogram-based approach: compares the count of
observations in bins just below and just above the threshold.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from causalpy.checks.base import CheckResult
from causalpy.experiments.base import BaseExperiment
from causalpy.experiments.regression_discontinuity import RegressionDiscontinuity
from causalpy.pipeline import PipelineContext


def _adjacent_bin_counts(
    running: np.ndarray, threshold: float, n_bins: int
) -> tuple[int, int]:
    """Count observations in the histogram bins that touch the threshold.

    ``n_bins`` equal-width bins are placed on each side, anchored at the
    threshold. Bin width is the longer finite side's span divided by
    ``n_bins``, so the two adjacent bins have the same width and their counts
    are comparable. Non-finite running values are ignored: they must not set
    the bin width or replace this comparison with a count of every observation.
    The bin below is ``[threshold - width, threshold)``. When the left span
    fits in one bin, every finite observation below the threshold is counted:
    rebuilding that edge as ``threshold - width`` can sit one ulp above the
    minimum and drop it. The bin above is ``[threshold, threshold + width)``,
    and includes its right edge when that edge is the outer edge of the
    above-side histogram.
    """
    if n_bins < 1:
        raise ValueError("n_bins must be a positive integer.")

    values = np.asarray(running, dtype=float)
    values = values[np.isfinite(values)]
    below = values[values < threshold]
    above = values[values >= threshold]
    if below.size == 0 and above.size == 0:
        return 0, 0

    span_below = float(threshold - below.min()) if below.size else 0.0
    span_above = float(above.max() - threshold) if above.size else 0.0
    span = max(span_below, span_above)
    if span == 0.0:
        return int(below.size), int(above.size)

    width = span / n_bins
    # Same rule as the right side: a side that fits in one bin is counted
    # whole. Comparing against the rebuilt edge drops a minimum that is one
    # ulp left of ``threshold - width``.
    if span_below <= width:
        n_left = int(below.size)
    else:
        n_left = int(np.sum(below >= threshold - width))
    if span_above <= width:
        n_right = int(above.size)
    else:
        n_right = int(np.sum(above < threshold + width))
    return n_left, n_right


class McCraryDensityTest:
    """Test for manipulation of the running variable at the threshold.

    Compares the density of observations just below and just above the
    treatment threshold using a histogram-based approach. The p-value comes
    from an exact two-sided binomial test that an observation in the two bins
    touching the threshold is equally likely to fall in either one.

    The check has no verdict (``passed=None``) when those bins hold too few
    observations for even the most uneven split to reach ``alpha``.

    ``z_statistic`` in the table and metadata describes the size and direction
    of the imbalance. It does not determine the p-value or the verdict.

    Parameters
    ----------
    n_bins : int, default 20
        Number of bins on each side of the threshold.
    alpha : float, default 0.05
        Significance level for the test.

    Examples
    --------
    >>> import causalpy as cp  # doctest: +SKIP
    >>> check = cp.checks.McCraryDensityTest(n_bins=20)  # doctest: +SKIP
    """

    applicable_methods: set[type[BaseExperiment]] = {RegressionDiscontinuity}

    def __init__(self, n_bins: int = 20, alpha: float = 0.05) -> None:
        self.n_bins = n_bins
        self.alpha = alpha

    def validate(self, experiment: BaseExperiment) -> None:
        """Verify the experiment is a RegressionDiscontinuity instance.

        Parameters
        ----------
        experiment : BaseExperiment
            Candidate experiment to validate.
        """
        if not isinstance(experiment, RegressionDiscontinuity):
            raise TypeError(
                "McCraryDensityTest requires a RegressionDiscontinuity experiment."
            )

    def run(
        self,
        experiment: BaseExperiment,
        context: PipelineContext,
    ) -> CheckResult:
        """Test for manipulation of the running variable at the threshold.

        Parameters
        ----------
        experiment : BaseExperiment
            The fitted RegressionDiscontinuity experiment.
        context : PipelineContext
            Pipeline context (unused; required by the check protocol).
        """
        rd = experiment
        threshold = rd.treatment_threshold  # type: ignore[attr-defined]
        running_var = rd.running_variable_name  # type: ignore[attr-defined]
        data = rd.data

        x = np.asarray(data[running_var].to_numpy(), dtype=float)
        n_below, n_above = _adjacent_bin_counts(x, float(threshold), self.n_bins)
        n_total = n_below + n_above

        if n_total == 0:
            return CheckResult(
                check_name="McCraryDensityTest",
                passed=None,
                text="No observations found around the threshold.",
            )

        prop_below = n_below / n_total
        prop_above = n_above / n_total

        # Standard error under the null of equal bin probabilities, so it stays
        # positive when one bin is empty.
        z_stat = float((prop_below - 0.5) / np.sqrt(0.25 / n_total))
        p_value = float(binomtest(n_below, n_total, p=0.5).pvalue)
        # No split of n_total observations is more extreme than an empty bin.
        min_p_value = float(binomtest(0, n_total, p=0.5).pvalue)
        passed = None if min_p_value > self.alpha else bool(p_value > self.alpha)

        table = pd.DataFrame(
            [
                {
                    "n_below": n_below,
                    "n_above": n_above,
                    "prop_below": prop_below,
                    "prop_above": prop_above,
                    "z_statistic": z_stat,
                    "p_value": p_value,
                    "threshold": threshold,
                }
            ]
        )

        if passed is None:
            text = (
                f"McCrary density test: too few observations near threshold "
                f"{threshold} to reach a verdict (p={p_value:.3f}). "
                f"Observations below: {n_below}, above: {n_above}. "
                f"Even with all {n_total} on one side, p would be "
                f"{min_p_value:.3f}, above alpha={self.alpha}."
            )
        elif passed:
            text = (
                f"McCrary density test: no evidence of manipulation at "
                f"threshold {threshold} (p={p_value:.3f}). "
                f"Observations below: {n_below}, above: {n_above}."
            )
        else:
            text = (
                f"McCrary density test: possible manipulation detected at "
                f"threshold {threshold} (p={p_value:.3f}). "
                f"Observations below: {n_below}, above: {n_above}."
            )

        return CheckResult(
            check_name="McCraryDensityTest",
            passed=passed,
            table=table,
            text=text,
            metadata={"z_statistic": z_stat, "p_value": p_value},
        )
