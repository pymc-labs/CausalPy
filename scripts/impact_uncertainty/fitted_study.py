"""Repeated fitted regression ITS and synthetic-control forecasts for issue #1556.

Score the public forecast arrays against matching untreated quantities. The
fixed-observation gap covers its target exactly when the forecast interval
covers the corresponding untreated baseline, with the endpoints reversed.
"""

import argparse
import json
import logging
import platform
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from functools import partial
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import arviz as az
import numpy as np
import pandas as pd
import xarray as xr
from pymc_extras.prior import Prior
from scipy.stats import norm

import causalpy as cp

HORIZON = 8
MASS = 0.95
SHIFT = 0.65
SEED = 5171556
MAX_RHAT = 1.01
MIN_ESS = 400
DONORS = ["a", "b"]
FORECASTS = {"mean": "mu", "outcome": "y_hat"}


@dataclass(frozen=True)
class Case:
    """One fixed pre- and post-period forecast design."""

    name: str
    method: str
    history: int
    autocorrelation: float = 0.0
    untreated_break: float = 0.0
    poor_donors: bool = False


CASES = (
    Case("ITS short", "ITS", 24),
    Case("ITS long", "ITS", 120),
    Case("ITS serial", "ITS", 120, autocorrelation=0.8),
    Case("ITS break", "ITS", 120, untreated_break=1.0),
    Case("SC short", "SC", 24),
    Case("SC long", "SC", 120),
    Case("SC serial", "SC", 120, autocorrelation=0.8),
    Case("SC poor donors", "SC", 120, poor_donors=True),
)


@dataclass(frozen=True)
class Simulation:
    """One training history with repeated conditional futures at a fixed design."""

    data: pd.DataFrame
    mean: np.ndarray
    shared_outcome: np.ndarray
    independent_outcome: np.ndarray
    selected: np.ndarray


def simulate(case: Case, seed: np.random.SeedSequence, futures: int) -> Simulation:
    """Draw a training history and paired future outcomes conditional on it."""
    pre_seed, shared_seed, independent_seed = seed.spawn(3)
    time = np.arange(case.history + HORIZON)
    trend = np.r_[
        np.linspace(-1.0, 1.0, case.history, endpoint=False),
        np.linspace(1.0, 1.25, HORIZON),
    ]
    data = pd.DataFrame({"trend": trend}, index=time)
    if case.method == "SC":
        common = 10 + 1.25 * np.cos(2 * np.pi * time / 16)
        spread = 6 + np.cos(2 * np.pi * time / 10)
        controls = np.column_stack([common - spread, common + spread])
        data[DONORS] = controls
        baseline = controls @ [0.45, 0.55]
        if case.poor_donors:
            # Donors miss a treated-only cycle and shift down at intervention. The treated unit stays on its untreated trajectory.
            baseline += 2.5 * np.cos(2 * np.pi * (time - case.history) / 32)
            data.loc[case.history :, DONORS] -= 1.5
    else:
        baseline = 10 + 1.5 * trend

    rho = case.autocorrelation
    innovation_sd = np.sqrt(1 - rho**2)
    pre_errors = np.random.default_rng(pre_seed).normal(size=case.history)
    for t in range(1, case.history):
        pre_errors[t] = rho * pre_errors[t - 1] + innovation_sd * pre_errors[t]

    mean = (
        baseline[case.history :]
        + case.untreated_break
        + pre_errors[-1] * rho ** np.arange(1, HORIZON + 1)
    )
    errors = np.stack(
        [
            np.random.default_rng(stream).normal(
                scale=innovation_sd, size=(futures, HORIZON)
            )
            for stream in (shared_seed, independent_seed)
        ]
    )
    for t in range(1, HORIZON):
        errors[..., t] += rho * errors[..., t - 1]

    # The sum of H serial residuals weights each innovation by a partial geometric sum.
    avg_sd = innovation_sd * np.linalg.norm(np.cumsum(rho ** np.arange(HORIZON)))
    avg_sd /= HORIZON
    selected = errors[0].mean(axis=1) > norm.ppf(0.9) * avg_sd
    observed = baseline.copy()
    observed[: case.history] += pre_errors
    observed[case.history :] = mean + errors[0, 0]
    data["y"] = observed
    return Simulation(data, mean, mean + errors[0], mean + errors[1], selected)


def fit(
    case: Case, simulation: Simulation, seed: int
) -> tuple[xr.Dataset, dict, cp.InterruptedTimeSeries | cp.SyntheticControl]:
    """Obtain post-period forecasts and sampling diagnostics from a public fit."""
    sample_kwargs = {"random_seed": seed}
    started = perf_counter()
    experiment: cp.InterruptedTimeSeries | cp.SyntheticControl
    if case.method == "ITS":
        model = cp.pymc_models.LinearRegression(
            priors={
                "beta": Prior(
                    "Normal",
                    mu=[10.0, 0.0],
                    sigma=[3.0, 3.0],
                    dims=["treated_units", "coeffs"],
                )
            },
            sample_kwargs=sample_kwargs,
        )
        experiment = cp.InterruptedTimeSeries(
            simulation.data, case.history, "y ~ 1 + trend", model=model
        ).fit()
        post_design = experiment.post_design["X"]
    else:
        donor_model = cp.pymc_models.WeightedSumFitter(
            priors={
                "y_hat": Prior(
                    "Normal",
                    sigma=Prior("HalfNormal", sigma=2.0, dims=["treated_units"]),
                    dims=["obs_ind", "treated_units"],
                )
            },
            sample_kwargs=sample_kwargs,
        )
        experiment = cp.SyntheticControl(
            simulation.data, case.history, DONORS, ["y"], model=donor_model
        ).fit()
        post_design = experiment.post_design["control"]

    forecasts = experiment.model.predict(
        post_design, out_of_sample=True
    ).posterior_predictive.to_dataset()
    xr.testing.assert_allclose(forecasts["mu"], experiment.result.predictions_post)
    for name in FORECASTS.values():
        np.testing.assert_array_equal(forecasts[name].obs_ind, post_design.obs_ind)
        assert np.isfinite(forecasts[name]).all()

    idata = experiment.idata
    assert idata is not None and experiment.result.score is not None
    params = idata.posterior.to_dataset()[["beta", "y_hat_sigma"]]
    divergences = int(idata.sample_stats["diverging"].sum())
    rhat = float(az.rhat(params, method="rank").to_dataarray().max(skipna=False))
    bulk = float(az.ess(params, method="bulk").to_dataarray().min(skipna=False))
    tail = float(az.ess(params, method="tail").to_dataarray().min(skipna=False))
    diagnostics = {
        "chains": params.sizes["chain"],
        "draws_per_chain": params.sizes["draw"],
        "divergences": divergences,
        "max_rhat": rhat,
        "min_bulk_ess": bulk,
        "min_tail_ess": tail,
        "pre_r2": float(experiment.result.score["unit_0_r2"]),
        "seconds": perf_counter() - started,
        "passed": divergences == 0
        and np.isfinite([rhat, bulk, tail]).all()
        and rhat < MAX_RHAT
        and bulk >= MIN_ESS
        and tail >= MIN_ESS,
    }
    return forecasts, diagnostics, experiment


def _hdi(draws: xr.DataArray) -> tuple[float, float]:
    lower, upper = np.asarray(az.hdi(draws, prob=MASS, skipna=True)).ravel()
    return float(lower), float(upper)


def check_public_summary(
    simulation: Simulation, experiment, forecasts: xr.Dataset
) -> None:
    """Check the current public summary and cumulative impact against forecast draws."""
    mu = forecasts["mu"].isel(treated_units=0, drop=True)
    y = xr.DataArray(
        simulation.shared_outcome[0], dims="obs_ind", coords={"obs_ind": mu.obs_ind}
    )
    gap = (y - mu).transpose("chain", "draw", "obs_ind")
    stored = experiment.result.impact_post
    if "treated_units" in stored.dims:
        stored = stored.isel(treated_units=0, drop=True)
    xr.testing.assert_allclose(
        gap.reset_coords(drop=True), stored.reset_coords(drop=True)
    )
    table = experiment.effect_summary(alpha=1 - MASS, relative=False).table
    for row, reduced in (
        ("average", gap.mean("obs_ind")),
        ("cumulative", gap.sum("obs_ind")),
    ):
        expected = [float(reduced.mean()), *_hdi(reduced), float((reduced > 0).mean())]
        columns = ["mean", "hdi_lower", "hdi_upper", "p_gt_0"]
        np.testing.assert_allclose(
            table.loc[row, columns].to_numpy(dtype=float), expected
        )


def aggregate(paths, scale):
    """Reduce time within each path."""
    return paths.sum(axis=-1) if scale == "total" else paths[..., -1]


def forecast_interval(
    prediction: xr.DataArray, scale: str
) -> tuple[float, float, float]:
    """Return the centre and HDI after reducing the forecast horizon within a draw."""
    if scale == "total":
        reduced = prediction.sum("obs_ind")
    else:
        reduced = prediction.isel(obs_ind=-1)
    return float(reduced.mean()), *_hdi(reduced)


def _count(mask: np.ndarray) -> tuple[int, int]:
    return int(mask.sum()), mask.size


def score(simulation: Simulation, forecasts: xr.Dataset, scale: str, band: str) -> dict:
    """Score interval accuracy for the matching baseline and against each coupling."""
    prediction = forecasts[FORECASTS[band]].isel(treated_units=0, drop=True)
    mean, lower, upper = forecast_interval(prediction, scale)
    truth = aggregate(simulation.mean, scale)
    shared = aggregate(simulation.shared_outcome, scale)
    independent = aggregate(simulation.independent_outcome, scale)
    shift = SHIFT * (HORIZON if scale == "total" else 1)
    selected = simulation.selected
    mean_covered = (lower <= truth) & (truth <= upper)
    shared_covered = (lower <= shared) & (shared <= upper)
    independent_covered = (lower <= independent) & (independent <= upper)
    own_covered = (
        np.broadcast_to(mean_covered, shared.shape)
        if band == "mean"
        else shared_covered
    )
    return {
        "scale": scale,
        "band": band,
        "width": upper - lower,
        "mean_gap_bias": truth - mean,
        "realised_gap_bias": float(shared.mean() - mean),
        "own_coverage": _count(own_covered),
        "shared_coverage": _count(shared_covered),
        "independent_coverage": _count(independent_covered),
        "selected_shared_coverage": _count(shared_covered[selected]),
        "selected_independent_coverage": _count(independent_covered[selected]),
        "null_positive": _count(shared > upper),
        "shift_positive": _count(shared + shift > upper),
    }


def replicate(
    item: tuple[Case, int, int],
    futures: int,
) -> tuple[dict, list[dict]]:
    """Run one independent history, with no resampling after diagnostic failure."""
    logging.getLogger("pymc").setLevel(logging.ERROR)
    case, index, seed = item
    data_seed, fit_seed = np.random.SeedSequence(seed).spawn(2)
    simulation = simulate(case, data_seed, futures)
    forecasts, diagnostic, experiment = fit(
        case, simulation, seed=int(fit_seed.generate_state(1)[0])
    )
    check_public_summary(simulation, experiment, forecasts)
    diagnostic = {"case": case.name, "replicate": index, **diagnostic}
    scores = [
        {
            "case": case.name,
            "replicate": index,
            "passed": diagnostic["passed"],
            **score(simulation, forecasts, scale, band),
        }
        for scale in ("last day", "total")
        for band in FORECASTS
    ]
    return diagnostic, scores


def ratio(values: list[tuple[int, int]]) -> tuple[float, float]:
    """Compute a ratio estimate and its standard error across independent clusters."""
    counts = np.asarray(values)
    denominator = counts[:, 1].mean()
    if denominator == 0:
        return float("nan"), float("nan")
    rate = counts[:, 0].mean() / denominator
    errors = (counts[:, 0] - rate * counts[:, 1]) / denominator
    se = errors.std(ddof=1) / np.sqrt(len(counts)) if len(counts) > 1 else float("nan")
    return rate, float(se)


def summarize(rows: pd.DataFrame, *, eligible_only: bool) -> pd.DataFrame:
    """Report estimates and Monte Carlo standard errors by independent history."""
    result = []
    group_keys = ["case", "scale", "band"]
    metrics = rows.columns.difference([*group_keys, "replicate", "passed"], sort=False)
    for (case, scale, band), group in rows.groupby(group_keys, sort=False):
        record = {
            "case": case,
            "scale": scale,
            "band": band,
            "histories": len(group),
            "eligible": int(group.passed.sum()),
        }
        selected = group.loc[group.passed] if eligible_only else group
        for key in metrics:
            if selected.empty:
                value, se = float("nan"), float("nan")
            elif isinstance(selected[key].iloc[0], tuple):
                value, se = ratio(selected[key].tolist())
            else:
                value, se = float(selected[key].mean()), float(selected[key].sem())
            record[key] = value
            record[f"{key}_mcse"] = se
        record["selected_futures"] = sum(
            n for _, n in selected.selected_shared_coverage
        )
        result.append(record)
    return pd.DataFrame(result)


def main() -> None:
    """Run the sampling study and write diagnostics and numerical results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--futures", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--case", action="append", choices=[case.name for case in CASES]
    )
    args = parser.parse_args()
    if min(args.repeats, args.futures, args.workers) < 1:
        parser.error("counts must be positive")
    tasks = [
        (
            case,
            index,
            int(np.random.SeedSequence([SEED, case_index, index]).generate_state(1)[0]),
        )
        for index in range(args.repeats)
        for case_index, case in enumerate(CASES)
        if args.case is None or case.name in args.case
    ]
    run = partial(replicate, futures=args.futures)
    diagnostics, scores = [], []
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, (diagnostic, measurements) in enumerate(pool.map(run, tasks), 1):
            diagnostics.append(diagnostic)
            scores.extend(measurements)
            if index % 10 == 0 or index == len(tasks):
                seconds = perf_counter() - started
                print(f"{index}/{len(tasks)} histories ({seconds:.1f} s)", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    scores = pd.DataFrame(scores)
    summarize(scores, eligible_only=False).to_csv(
        args.output / "metrics-all.csv", index=False, float_format="%.6f"
    )
    summarize(scores, eligible_only=True).to_csv(
        args.output / "metrics.csv", index=False, float_format="%.6f"
    )
    pd.DataFrame(diagnostics).to_csv(
        args.output / "diagnostics.csv", index=False, float_format="%.6f"
    )
    metadata = {
        "histories_per_case": args.repeats,
        "futures_per_history": args.futures,
        "workers": args.workers,
        "horizon": HORIZON,
        "interval_mass": MASS,
        "daily_shift": SHIFT,
        "cases": [
            asdict(case)
            for case in CASES
            if args.case is None or case.name in args.case
        ],
        "mcmc": "library defaults with fixed seeds",
        "diagnostics": {
            "zero_divergences": True,
            "max_rhat": MAX_RHAT,
            "min_ess": MIN_ESS,
        },
        "seed": SEED,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {
            name: version(name)
            for name in (
                "arviz",
                "CausalPy",
                "numpy",
                "pandas",
                "pymc",
                "pymc-extras",
                "pytensor",
                "scipy",
                "xarray",
            )
        },
        "seconds": round(perf_counter() - started, 1),
    }
    (args.output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
