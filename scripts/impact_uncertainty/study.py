"""Gaussian reference experiments for #1555. Run from the checkout with uv run.

These are mathematical benchmarks, independent of CausalPy's implementation.
The unit is daily revenue in thousands of pounds. The summaries use totals.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm

truth = {
    "level": 100.0,  # thousand GBP per day
    "lift": 5.0,  # thousand GBP per treated day
    "weight": 0.5,  # first donor's share
    "training_spread": 40.0,  # difference between donor revenues, thousand GBP
}
REPEATS = 50_000
Z = norm.ppf(0.975)


@dataclass(frozen=True)
class Case:
    """One forecast design. All SDs are in daily outcome units."""

    name: str
    days: int
    history: int = 0  # zero denotes a known baseline
    noise: float = 10.0
    origin: float = 0.0  # SD of the forecast-origin state about its known mean
    step: float = 0.0  # random-walk innovation SD
    rho: float = 0.0  # correlation between adjacent post-period residuals
    ignore_rho: bool = False
    break_size: float = 0.0  # unmodelled post-period change, both potential outcomes
    donor_spread: float | None = None


CASES = (
    Case("known mean", 1),
    Case("short history", 1, history=10),
    Case("long history", 1, history=1000),
    Case("week", 7, history=100),
    Case("month", 28, history=100),
    Case("low noise", 28, history=100, noise=2),
    Case("donors", 7, history=100, donor_spread=40),
    Case("donors diverge", 7, history=100, donor_spread=120),
    Case("no shocks", 7, noise=0),
    Case("origin only", 7, noise=0, origin=3),
    Case("process only", 7, noise=0, step=3),
    Case("walk day", 1, step=3),
    Case("walk week", 7, step=3),
    Case("walk month", 28, step=3),
    Case("serial", 28, rho=0.8),
    Case("serial ignored", 28, rho=0.8, ignore_rho=True),
    Case("baseline break", 28, history=100, break_size=5),
)


def forecast(case, rng):
    """Generate the sufficient statistic of a Gaussian training sample."""
    level = truth["level"]
    if not case.history:
        return level, 0.0
    error_sd = case.noise / np.sqrt(case.history)
    error = rng.normal(0, error_sd, REPEATS)
    if case.donor_spread is None:
        return level + error, error_sd

    # Two donors with a constant training spread. The estimated share has a Gaussian sampling law. All simulated weights are interior for this high-information design.
    share = truth["weight"] + error / truth["training_spread"]
    assert ((share > 0) & (share < 1)).all()
    lower = level - truth["weight"] * case.donor_spread
    return lower + share * case.donor_spread, error_sd * (
        case.donor_spread / truth["training_spread"]
    )


def experiment(case):
    """Simulate paired potential outcomes and score three candidate intervals."""
    # Matched seeds isolate the change in assumed covariance for the serial pair.
    seed_name = case.name.removesuffix(" ignored")
    rng = np.random.default_rng(sum(map(ord, "impact study " + seed_name)))
    level_estimate, level_sd = forecast(case, rng)
    h = case.days
    state = np.cumsum(rng.normal(0, case.step, (REPEATS, h)), axis=1)
    if case.origin:
        state += rng.normal(0, case.origin, (REPEATS, 1))
    errors = rng.normal(0, case.noise, (REPEATS, h))
    for t in range(1, h):
        errors[:, t] = (
            case.rho * errors[:, t - 1] + np.sqrt(1 - case.rho**2) * errors[:, t]
        )

    # Each row is one world. A fixed additive treatment shares all shocks with its untreated potential outcome.
    untreated_mean = h * (truth["level"] + case.break_size)
    signal = untreated_mean + state.sum(axis=1)
    untreated = signal + errors.sum(axis=1)
    estimate = h * level_estimate
    level_var = (h * level_sd) ** 2
    state_var = (h * case.origin) ** 2 + case.step**2 * h * (h + 1) * (2 * h + 1) / 6
    lags = np.arange(1, h)
    rho = 0 if case.ignore_rho else case.rho
    error_var = case.noise**2 * (h + 2 * np.sum((h - lags) * rho**lags))
    targets = {
        "mean": (untreated_mean, level_var),
        "signal": (signal, level_var + state_var),
        "outcome": (untreated, level_var + state_var + error_var),
    }
    for target, (baseline, variance) in targets.items():
        radius = Z * np.sqrt(variance)
        null_gap = untreated - estimate
        treated = untreated + h * truth["lift"]
        gap = treated - estimate
        # Translating the interval by observed revenue reverses its endpoints.
        matched = np.abs(gap - (treated - baseline)) <= radius
        covered = np.abs(gap - h * truth["lift"]) <= radius
        assert np.array_equal(covered, np.abs(null_gap) <= radius)
        if target == "outcome":
            assert np.array_equal(covered, matched)
        if not (case.ignore_rho or case.break_size):
            # 50k Gaussian repetitions give a 0.10 percentage point MC standard error at 95%. A known constant has exact coverage.
            expected = 0.95 if variance else 1.0
            assert abs(matched.mean() - expected) < 0.006, (case.name, target)
        yield {
            "case": case.name,
            "days": h,
            "interval": target,
            "own_target_pct": 100 * matched.mean(),
            "realised_pct": 100 * covered.mean(),
            "null_positive_pct": 100 * (null_gap > radius).mean(),
            "lift_positive_pct": 100 * (gap > radius).mean(),
            "total_bias": np.mean(gap - h * truth["lift"]),
            "total_width": 2 * radius,
        }


def coupling():
    """Keep the observed data identical while varying the unobserved pairing."""
    rng = np.random.default_rng(sum(map(ord, "paired shocks")))
    z1, independent = rng.normal(size=(2, REPEATS))
    high = z1 > norm.ppf(0.90)
    for correlation in (0.0, 0.8, 1.0):
        z0 = correlation * z1 + np.sqrt(1 - correlation**2) * independent
        # Units are standard deviations. Both potential outcomes have mean zero.
        realised = z1 - z0
        covered = np.abs(z1 - realised) <= Z
        assert abs(covered.mean() - 0.95) < 0.006
        yield {
            "correlation": correlation,
            "overall_pct": 100 * covered.mean(),
            "high_pct": 100 * covered[high].mean(),
            "high_count": int(high.sum()),
            "high_gap": z1[high].mean(),
            "high_true_effect": realised[high].mean(),
        }


def main():
    """Check negative controls and print reproducible results."""
    table = pd.DataFrame(row for case in CASES for row in experiment(case))
    outcomes = table[table.interval == "outcome"].set_index("case")
    assert outcomes.loc["serial ignored", "realised_pct"] < 60
    assert outcomes.loc["baseline break", "null_positive_pct"] > 50
    means = table[table.interval == "mean"].set_index("case")
    assert means.loc["long history", "realised_pct"] < 10
    assert outcomes.loc["donors", "realised_pct"] > 90
    np.testing.assert_allclose(
        outcomes.loc["origin only", "total_width"], 2 * Z * 7 * 3
    )
    # Independent marginal draws preserve each day's variance but discard the walk's covariance.
    horizons = np.arange(1, 29)
    daily_variances = 9 * horizons + 100
    naive_width = 2 * Z * np.sqrt(daily_variances.sum())
    joint_width = outcomes.loc["walk month", "total_width"]
    naive_coverage = 2 * norm.cdf(Z * naive_width / joint_width) - 1
    assert naive_coverage < 0.5
    print(
        f"Broken 28-day walk paths: width {naive_width:.2f}, coverage {naive_coverage:.2%}"
    )
    paired = pd.DataFrame(coupling())
    assert paired.iloc[0].high_pct > 92 and paired.iloc[-1].high_pct < 80
    print(table.to_string(index=False, float_format="{:.2f}".format))
    print(paired.to_string(index=False, float_format="{:.2f}".format))


if __name__ == "__main__":
    main()
