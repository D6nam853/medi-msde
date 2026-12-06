"""Plot mean AUC and AP of MSDE-GDE, MSDE-distance and MSDE-MLP versus the
abnormal fraction of the test cohort (5%, 10%, 15% and the benchmark cohorts).

Reads:
    results/results_prevalence_sensitivity/all_results.csv        (MSDE-GDE)
    results/results_prevalence_msde_distance/all_results.csv      (MSDE-distance)
    results/results_prevalence_msde_mlp_surrogate_30_70/all_results.csv (MSDE-MLP)
    results/results_biomedclip_detectors/all_results.csv          (benchmark cohorts)
Writes paper_figures/prevalence_sensitivity.{pdf,png}.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_paper_figures import COLORS, configure_matplotlib, save_figure

R = Path("results")
CONDS = ["p05", "p10", "p15"]
XLABELS = ["5%", "10%", "15%", "Benchmark\n(40–70%)"]
METRICS = [("auc", "AUC"), ("ap", "AP")]


def run_means(df, keys):
    """Mean over datasets per run, then mean/std over runs, per condition."""
    per_run = df.groupby(["condition"] + keys)[["auc", "ap"]].mean().reset_index()
    return per_run.groupby("condition")[["auc", "ap"]].agg(["mean", "std"])


def main():
    configure_matplotlib()
    gde = run_means(pd.read_csv(R / "results_prevalence_sensitivity/all_results.csv"), ["repeat"])
    dist = run_means(pd.read_csv(R / "results_prevalence_msde_distance/all_results.csv"), ["repeat"])
    mlp = run_means(pd.read_csv(R / "results_prevalence_msde_mlp_surrogate_30_70/all_results.csv"),
                    ["split", "repeat"])
    det = pd.read_csv(R / "results_biomedclip_detectors/all_results.csv")
    bench = det.groupby("method")[["auc", "ap"]].mean()

    series = [
        ("MSDE-GDE", gde, bench.loc["msde-gde"], None, COLORS["red"], "o"),
        ("MSDE-distance", dist, bench.loc["msde-distance"], None, COLORS["orange"], "s"),
        ("MSDE-MLP (30/70)", mlp, None, mlp.loc["full"], COLORS["blue"], "^"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    x = np.arange(4)
    for ax, (metric, label) in zip(axes, METRICS):
        for name, tab, bench_row, full_row, color, marker in series:
            m = [tab.loc[c, (metric, "mean")] for c in CONDS]
            s = [tab.loc[c, (metric, "std")] for c in CONDS]
            if full_row is not None:
                m.append(full_row[(metric, "mean")])
                s.append(full_row[(metric, "std")])
            else:
                m.append(bench_row[metric])
                s.append(0.0)
            ax.plot(x[:3], m[:3], color=color, linewidth=1.6, marker=marker,
                    markersize=5, label=name)
            ax.errorbar(x[:3], m[:3], yerr=s[:3], fmt="none", ecolor=color,
                        elinewidth=0.8, capsize=2)
            ax.plot(x[3], m[3], marker=marker, color=color, markersize=6,
                    markeredgecolor=COLORS["dark"], markeredgewidth=0.6, linestyle="none")
        if metric == "ap":
            ax.plot(x[:3], [0.05, 0.10, 0.15], color=COLORS["neutral"],
                    linestyle=":", linewidth=1.0, label="Random scorer")
        ax.axvline(2.5, color=COLORS["grid"], linewidth=1.0, linestyle="--")
        ax.set_xticks(x)
        ax.set_xticklabels(XLABELS)
        ax.set_xlabel("Abnormal fraction of the test cohort")
        ax.set_ylabel(f"Mean {label}")
        ax.set_ylim(0.0 if metric == "ap" else 0.6, 1.0)
        ax.grid(axis="y", color=COLORS["grid"], linewidth=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(label)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save_figure(fig, Path("paper_figures"), "prevalence_sensitivity")


if __name__ == "__main__":
    main()
