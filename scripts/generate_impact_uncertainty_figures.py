#   Copyright 2026 - 2026 The PyMC Labs Developers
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
"""Regenerate the explanatory SVGs for the impact uncertainty knowledgebase."""

from pathlib import Path
from statistics import NormalDist

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator, StrMethodFormatter

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "docs/source/_static/uncertainty"
INK = "#172f45"
SECONDARY = "#415d73"
BASELINE = "#087267"
PREDICTIVE = "#554099"
GRID = "#d8e0ea"
CANVAS = "#ffffff"

STYLE = {
    "axes.edgecolor": GRID,
    "axes.labelcolor": INK,
    "axes.linewidth": 0.8,
    "figure.facecolor": CANVAS,
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "savefig.facecolor": CANVAS,
    "svg.fonttype": "none",
    "svg.hashsalt": "causalpy-impact-uncertainty",
    "text.color": INK,
    "xtick.color": SECONDARY,
    "ytick.color": SECONDARY,
}


def save_figure(fig: Figure, filename: str, title: str) -> None:
    """Save a reproducible SVG with a fixed canvas for both docs themes."""
    path = OUTPUT_DIR / filename
    fig.savefig(path, metadata={"Date": None, "Title": title})
    # Matplotlib leaves spaces at line breaks inside SVG paths.
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")
    plt.close(fig)


def show_interval(
    ax: Axes, point: float, lower: float, upper: float, *, mean_label: str
) -> None:
    """Plot a bare expectation point and a predictive interval with its mean."""
    ax.plot(point, 1, "o", color=BASELINE, markersize=9, zorder=4)
    ax.errorbar(
        point,
        0,
        xerr=[[point - lower], [upper - point]],
        fmt="o",
        color=PREDICTIVE,
        markerfacecolor=CANVAS,
        markersize=6.5,
        elinewidth=3,
        capsize=6,
        capthick=1.6,
        zorder=4,
    )
    ax.set(
        ylim=(-0.43, 1.48),
        yticks=(1, 0),
        yticklabels=(mean_label, "95% predictive\ninterval"),
    )
    ax.tick_params(axis="both", length=0, pad=7)
    ax.spines[["left", "right", "top"]].set_visible(False)


def plot_monday_revenue() -> None:
    """Reflect an untreated interval around the fixed observed outcome."""
    observed = 110
    expected = 100
    lower, upper = 80, 120
    fig, (revenue, gap) = plt.subplots(2, figsize=(7.2, 4.4))
    fig.subplots_adjust(left=0.203, right=0.965, top=0.898, bottom=0.124, hspace=0.89)

    show_interval(revenue, expected, lower, upper, mean_label="Known mean")
    revenue.set(
        xlim=(71, 128), xticks=(80, 90, 100, 110, 120), xlabel="Untreated revenue (£k)"
    )
    revenue.set_title(
        "Untreated revenue on Monday", loc="left", fontsize=13, weight="bold", pad=12
    )
    revenue.axvline(observed, color=SECONDARY, lw=1.2, ls=(0, (4, 3)))
    revenue.text(
        observed + 1, 1.1, "Observed £110k", ha="left", color=SECONDARY, fontsize=11.5
    )

    show_interval(
        gap,
        observed - expected,
        observed - upper,
        observed - lower,
        mean_label="Gap from mean",
    )
    gap.set(
        xlim=(-19, 38),
        xticks=(-10, 0, 10, 20, 30),
        xlabel="Observed minus untreated revenue (£k)",
    )
    gap.set_title(
        "Difference with £110k observed", loc="left", fontsize=13, weight="bold", pad=12
    )
    gap.axvline(0, color=SECONDARY, lw=1.2, ls=(0, (4, 3)))
    gap.text(-1.0, 1.1, "No difference", ha="right", color=SECONDARY, fontsize=11.5)
    gap.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))

    save_figure(
        fig,
        "observed-and-untreated-outcomes.svg",
        "Known mean and predictive interval for Monday revenue",
    )


def plot_cumulative_random_walk() -> None:
    """Compare joint and independent sums of the same daily forecasts."""
    process_sd = 3
    measurement_sd = 10
    days = np.arange(1, 29)
    quantile = NormalDist().inv_cdf(0.975)
    # Each process shock appears in every later state. At horizon H, the
    # shocks therefore have multipliers H, H-1, …, 1 in the total.
    shared_variance = process_sd**2 * np.cumsum(days**2)
    measurement_variance = days * measurement_sd**2
    independent_variance = process_sd**2 * np.cumsum(days)
    joint_radius = quantile * np.sqrt(shared_variance + measurement_variance)
    independent_radius = quantile * np.sqrt(independent_variance + measurement_variance)

    fig, ax = plt.subplots(figsize=(7.2, 4.55))
    fig.subplots_adjust(left=0.143, right=0.964, top=0.724, bottom=0.158)
    fig.text(
        0.143,
        0.931,
        "Uncertainty in cumulative untreated revenue",
        fontsize=14,
        weight="bold",
    )
    fig.text(
        0.143,
        0.875,
        "Random walk with known origin and parameters",
        fontsize=11.5,
        color=SECONDARY,
    )
    fig.text(
        0.143,
        0.832,
        "Process noise SD £3k · Measurement noise SD £10k",
        fontsize=11.5,
        color=SECONDARY,
    )
    ax.fill_between(
        days,
        -joint_radius,
        joint_radius,
        facecolor="#ded8f1",
        edgecolor=PREDICTIVE,
        linewidth=1.7,
        label="Joint random-walk paths",
    )
    ax.fill_between(
        days,
        -independent_radius,
        independent_radius,
        facecolor="#e4f2ef",
        edgecolor=BASELINE,
        linestyle=(0, (4, 3)),
        linewidth=1.5,
        label="Daily independence (misspecified)",
    )
    ax.axhline(0, color=SECONDARY, lw=0.8, zorder=3)
    ax.legend(
        title="Nominal 95% intervals for the total",
        title_fontsize=11,
        fontsize=11.4,
        loc="upper left",
        frameon=False,
        handlelength=2.5,
        borderpad=0.5,
    )
    ax.set(
        xlim=(1, 28),
        ylim=(-575, 600),
        xlabel="Forecast horizon (days)",
        ylabel="Total deviation from mean (£k)",
    )
    ax.xaxis.set_major_locator(FixedLocator([1, 7, 14, 21, 28]))
    ax.yaxis.set_major_locator(FixedLocator([-500, -250, 0, 250, 500]))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.tick_params(axis="both", length=0, pad=7)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=0.7)
    ax.spines[["left", "right", "top"]].set_visible(False)

    save_figure(
        fig,
        "cumulative-random-walk.svg",
        "Cumulative prediction intervals for a random walk",
    )


def main() -> None:
    """Render both figures into the Sphinx static assets directory."""
    OUTPUT_DIR.mkdir(exist_ok=True, parents=True)
    with mpl.rc_context(STYLE):
        plot_monday_revenue()
        plot_cumulative_random_walk()


if __name__ == "__main__":
    main()
