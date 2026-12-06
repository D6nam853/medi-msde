"""Low-prevalence evaluation of the inductive MSDE-MLP.

MSDE-MLP scores every held-out image independently, so the score of an image
does not depend on which other images are evaluated with it. Lowering the
abnormal fraction of the held-out set therefore only changes which scored
images enter the metrics. For each saved held-out score file of a surrogate
run, all held-out normal images are kept and abnormal images are subsampled to
approximately 5%, 10% and 15% prevalence (5 repeats per split).

Labels are used only to build the prevalence-controlled sets and compute
metrics.

Example:
    python test_prevalence_msde_mlp.py --run-dir results/results_surrogate_30_70
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark_utils import compute_metrics

DATASETS = ["rsna", "vin", "brain", "lag", "brats", "c16", "isic"]
PREVALENCES = (0.05, 0.10, 0.15)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path,
                        default=Path("results/results_surrogate_30_70"))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-dir", type=Path,
                        default=Path("results/results_prevalence_msde_mlp"))
    args = parser.parse_args()

    rows = []
    for dataset in DATASETS:
        for score_file in sorted((args.run_dir / dataset).glob("split_*/heldout_scores.csv")):
            split = int(score_file.parent.name.split("_")[1])
            df = pd.read_csv(score_file)
            y = df["label"].to_numpy().astype(int)
            s = df["score"].to_numpy(dtype=float)
            normal = np.flatnonzero(y == 0)
            abnormal = np.flatnonzero(y == 1)

            full = compute_metrics(y, s)
            rows.append(dict(dataset=dataset, split=split, repeat=0,
                             condition="full", requested_prevalence=np.nan,
                             actual_prevalence=len(abnormal) / len(y),
                             n_normal=len(normal), n_anomalies=len(abnormal),
                             auc=full["auc"], ap=full["ap"],
                             precision_at_n=full["precision_at_n"]))

            for p in PREVALENCES:
                n_ab = int(round(len(normal) * p / (1.0 - p)))
                n_ab = min(max(n_ab, 1), len(abnormal))
                for r in range(args.repeats):
                    rng = np.random.default_rng(args.seed + 1000 * split + r)
                    sel_ab = rng.choice(abnormal, size=n_ab, replace=False)
                    idx = np.concatenate([normal, sel_ab])
                    m = compute_metrics(y[idx], s[idx])
                    rows.append(dict(dataset=dataset, split=split, repeat=r,
                                     condition=f"p{int(round(p * 100)):02d}",
                                     requested_prevalence=p,
                                     actual_prevalence=n_ab / len(idx),
                                     n_normal=len(normal), n_anomalies=n_ab,
                                     auc=m["auc"], ap=m["ap"],
                                     precision_at_n=m["precision_at_n"]))

    res = pd.DataFrame(rows)
    args.save_dir.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.save_dir / "all_results.csv", index=False)

    by_ds = res.groupby(["dataset", "condition"]).agg(
        n_normal=("n_normal", "mean"), n_anomalies=("n_anomalies", "mean"),
        auc_mean=("auc", "mean"), auc_std=("auc", "std"),
        ap_mean=("ap", "mean"), ap_std=("ap", "std"),
        precision_at_n_mean=("precision_at_n", "mean"),
        precision_at_n_std=("precision_at_n", "std"),
    ).reset_index()
    by_ds.to_csv(args.save_dir / "summary_by_dataset.csv", index=False)

    # Mean over datasets per (split, repeat), then mean/std over runs.
    per_run = res.groupby(["condition", "split", "repeat"])[
        ["auc", "ap", "precision_at_n"]].mean().reset_index()
    overall = per_run.groupby("condition").agg(
        auc_mean=("auc", "mean"), auc_std=("auc", "std"),
        ap_mean=("ap", "mean"), ap_std=("ap", "std"),
        precision_at_n_mean=("precision_at_n", "mean"),
        precision_at_n_std=("precision_at_n", "std"),
    ).reset_index()
    overall.to_csv(args.save_dir / "summary_overall.csv", index=False)
    print(overall.to_string(index=False))


if __name__ == "__main__":
    main()
