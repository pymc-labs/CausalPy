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
"""Generate paired plot design mockups with an illustrative Gaussian model."""

from pathlib import Path
from statistics import NormalDist

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator, StrMethodFormatter

INK = "#152b45"
TEXT = "#3d526b"
GRID = "#dde6ef"
PRE_PERIOD = "#f2f6fa"
OBSERVED = "#18334f"
MEAN = "#086a65"
PREDICTION = "#6050a5"
INTERVAL_MASS = 0.94
FIG_SIZE = (10, 8.8)


def make_mockups() -> None:
    """Render matched axes for expectation and predictive differences."""
    weeks = np.arange(-16, 20)
    post = weeks >= 0
    post_weeks = weeks[post]
    post_count = np.arange(1, post_weeks.size + 1)
    donor_a = 102 + 8 * np.sin(weeks / 3.1) + 0.15 * weeks
    donor_b = 97 + 6 * np.cos(weeks / 2.4) + 0.08 * weeks
    baseline = 0.62 * donor_a + 0.38 * donor_b
    weight_scale = 0.085 * (donor_a - donor_b)
    level_sd = 1.7
    residual_sd = 7.5

    # The same uncertain weight and level apply to every week in a trajectory.
    # Independent observation residuals contribute once per week.
    variation = level_sd**2 + weight_scale**2
    total_variation = (post_count * level_sd) ** 2 + np.cumsum(weight_scale[post]) ** 2
    rng = np.random.default_rng(8)
    observed = baseline + rng.normal(0, residual_sd, weeks.size) + post * 6.5
    difference = (observed - baseline)[post]
    total_difference = np.cumsum(difference)
    critical_value = NormalDist().inv_cdf((1 + INTERVAL_MASS) / 2)

    band_names = {
        MEAN: (
            "94% posterior credible interval for the expected outcome",
            "94% credible interval for the gap from the expected outcome",
            "The bands include uncertainty in the baseline level and donor weight.",
            "The cumulative band carries the same baseline uncertainty across weeks.",
            "conditional-mean",
        ),
        PREDICTION: (
            "94% posterior predictive interval for an untreated outcome",
            "94% interval for the gap from a predictive outcome",
            "The bands include uncertainty in the baseline level and donor weight, plus weekly outcome variation.",
            "The cumulative band sums each trajectory with its shared baseline and independent weekly residuals.",
            "predictive-outcome",
        ),
    }
    with mpl.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "text.color": INK,
            "axes.labelcolor": TEXT,
            "axes.edgecolor": GRID,
            "axes.linewidth": 0.8,
            "xtick.color": TEXT,
            "ytick.color": TEXT,
            "legend.fontsize": 9,
        }
    ):
        for color, labels in band_names.items():
            outcome_label, difference_label, note, aggregation, target = labels
            predictive = target == "predictive-outcome"
            variance = variation + (residual_sd**2 if predictive else 0)
            cumulative_variance = total_variation + (
                post_count * residual_sd**2 if predictive else 0
            )
            point_radius = critical_value * np.sqrt(variance)
            cumulative_radius = critical_value * np.sqrt(cumulative_variance)
            title = (
                "Difference from a possible untreated outcome"
                if predictive
                else "Difference from the expected untreated outcome"
            )

            fig, axes = plt.subplots(3, sharex=True, figsize=FIG_SIZE)
            fig.subplots_adjust(
                left=0.112, right=0.967, top=0.795, bottom=0.194, hspace=0.60
            )
            fig.text(
                0.112,
                0.952,
                "ILLUSTRATIVE SYNTHETIC CONTROL",
                color=TEXT,
                fontsize=10,
                weight="bold",
            )
            fig.text(0.112, 0.911, title, fontsize=20, weight="bold")
            fig.text(
                0.112,
                0.873,
                "Fixed donor paths · Pre-period replications and post-period untreated forecasts"
                if predictive
                else "Fixed donor paths · Expected weekly revenue before and after the intervention",
                fontsize=11,
                color=TEXT,
            )

            for ax in axes:
                ax.axvspan(-16, 0, color=PRE_PERIOD, linewidth=0, zorder=0)
                ax.axvline(0, color=TEXT, linewidth=1, linestyle=(0, (4, 3)), zorder=3)
                ax.grid(axis="y", color=GRID, linewidth=0.7)
                ax.set_axisbelow(True)
                ax.spines[["top", "right", "left"]].set_visible(False)
                ax.tick_params(axis="both", length=0, pad=7, labelsize=10)
                ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))

            axes[0].set(xlim=(-16, 19), ylim=(72, 138), ylabel="USD thousands")
            axes[0].set_title(
                "Observed revenue and untreated baseline",
                loc="left",
                pad=28,
                fontsize=12,
                weight="bold",
            )
            band = axes[0].fill_between(
                weeks,
                baseline - point_radius,
                baseline + point_radius,
                color=color,
                alpha=0.20,
                edgecolor="none",
                label=outcome_label,
            )
            factual = axes[0].plot(
                weeks,
                observed,
                color=OBSERVED,
                linewidth=1.6,
                marker="o",
                markersize=3.3,
                label="Observed",
            )[0]
            counterfactual = axes[0].plot(
                weeks,
                baseline,
                color=MEAN,
                linewidth=2,
                linestyle=(0, (5, 3)),
                label="Mean untreated revenue",
            )[0]
            axes[0].legend(
                handles=[factual, counterfactual, band],
                loc="lower left",
                bbox_to_anchor=(-0.008, 1.008),
                ncol=3,
                frameon=False,
                handlelength=2.2,
                columnspacing=1.8,
            )

            for ax, values, radius, name, legend, limits in (
                (
                    axes[1],
                    difference,
                    point_radius[post],
                    "Weekly difference",
                    difference_label,
                    (-30, 40),
                ),
                (
                    axes[2],
                    total_difference,
                    cumulative_radius,
                    "Cumulative difference",
                    (
                        "94% cumulative predictive difference interval"
                        if predictive
                        else "94% cumulative credible interval for the gap from the expected outcome"
                    ),
                    (-55, 240),
                ),
            ):
                ax.set(ylim=limits, ylabel="USD thousands")
                ax.set_title(name, loc="left", pad=27, fontsize=12, weight="bold")
                ax.axhline(0, color=GRID, linewidth=1.4)
                ribbon = ax.fill_between(
                    post_weeks,
                    values - radius,
                    values + radius,
                    color=color,
                    alpha=0.20,
                    edgecolor="none",
                    label=legend,
                )
                line = ax.plot(
                    post_weeks,
                    values,
                    color=MEAN,
                    linewidth=2,
                    label="Sum of observed minus posterior mean"
                    if ax is axes[2]
                    else "Observed minus posterior mean",
                )[0]
                ax.legend(
                    handles=[line, ribbon],
                    loc="lower left",
                    bbox_to_anchor=(-0.008, 1.009),
                    frameon=False,
                    ncol=2,
                    handlelength=2.2,
                    columnspacing=1.8,
                )

            axes[2].xaxis.set_major_locator(MultipleLocator(4))
            axes[2].set_xlabel("Week relative to intervention", labelpad=12)
            axes[0].annotate(
                "Intervention",
                xy=(0, 0.94),
                xycoords=("data", "axes fraction"),
                xytext=(7, 0),
                textcoords="offset points",
                ha="left",
                va="top",
                fontsize=9,
                color=TEXT,
            )
            fig.text(
                0.112,
                0.111,
                "WHAT THE BANDS INCLUDE",
                fontsize=9.5,
                weight="bold",
                color=color,
            )
            fig.text(0.112, 0.085, note, fontsize=9.4, color=TEXT)
            fig.text(0.112, 0.062, aggregation, fontsize=9.4, color=TEXT)
            fig.text(
                0.112,
                0.032,
                "Simulated data · Pointwise equal-tailed intervals under the illustrative Gaussian model.",
                fontsize=9,
                color=TEXT,
            )
            fig.savefig(Path(__file__).with_name(f"illustrative-{target}.png"), dpi=170)
            plt.close(fig)


if __name__ == "__main__":
    make_mockups()
