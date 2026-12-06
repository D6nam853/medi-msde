"""Low-prevalence sensitivity for the original cumulative-distance MSDE score.

This is the fully unsupervised test-cohort scoring variant from
``MSDE_implementation.py``. For each condition, all normal test images are kept
and abnormal test images are sampled to approximately 5%, 10%, or 15% prevalence.
The cumulative MSDE displacement is used as the anomaly score; no GDE or normal
training reference is fitted.

Training-normal statistics are still used for feature standardisation, matching
the earlier ``msde-distance`` detector benchmark. Labels are used only to build
the prevalence-controlled cohorts and compute metrics.

Example:
    python test_prevalence_msde_distance.py --datasets all --repeats 5 --seed 42
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from MSDE_implementation import mean_shift_manifold_learning
from benchmark_utils import compute_metrics


DATASETS = ["rsna", "vin", "brain", "lag", "brats", "c16", "isic"]
PREVALENCES = (0.05, 0.10, 0.15)

# Exact configuration used by benchmark_biomedclip_detectors.py for msde-distance.
MSDE_DISTANCE_K = 100
MSDE_DISTANCE_LR = 0.1
MSDE_DISTANCE_MAX_ITERS = 6
MSDE_DISTANCE_SHIFT_THRESH = 0.003
MSDE_DISTANCE_NBD_THRESHOLD = 70


def load_features(feature_dir: Path):
    train_x = np.load(feature_dir / "train_features.npy")
    train_y = np.load(feature_dir / "train_labels.npy")
    test_x = np.load(feature_dir / "test_features.npy")
    test_y = np.load(feature_dir / "test_labels.npy")
    test_names = np.load(feature_dir / "test_names.npy", allow_pickle=True)
    return train_x, train_y, test_x, test_y, test_names


def build_cohort(
    test_x: np.ndarray,
    test_y: np.ndarray,
    test_names: np.ndarray,
    target_prevalence: float,
    seed: int,
):
    normal_indices = np.flatnonzero(test_y == 0)
    abnormal_indices = np.flatnonzero(test_y == 1)
    if len(normal_indices) == 0 or len(abnormal_indices) == 0:
        raise ValueError("Each dataset needs normal and abnormal test images")

    n_anomalies = int(round(
        len(normal_indices) * target_prevalence / (1.0 - target_prevalence)
    ))
    n_anomalies = min(max(n_anomalies, 1), len(abnormal_indices))

    rng = np.random.default_rng(seed)
    selected_abnormal = rng.choice(
        abnormal_indices, size=n_anomalies, replace=False
    )
    selected_indices = np.concatenate([normal_indices, selected_abnormal])
    selected_indices = rng.permutation(selected_indices)

    return (
        test_x[selected_indices],
        test_y[selected_indices],
        test_names[selected_indices],
        selected_indices,
        n_anomalies / len(selected_indices),
    )


def distance_scores(test_x: np.ndarray) -> np.ndarray:
    """Return the original cumulative-distance MSDE anomaly score."""
    _, total_distance = mean_shift_manifold_learning(
        test_x,
        k=min(MSDE_DISTANCE_K, len(test_x) - 1),
        nbd_sample_count_threshold=MSDE_DISTANCE_NBD_THRESHOLD,
        learning_rate=MSDE_DISTANCE_LR,
        max_iters_shift=MSDE_DISTANCE_MAX_ITERS,
        shift_threshold=MSDE_DISTANCE_SHIFT_THRESH,
    )
    standardized_distance = StandardScaler().fit_transform(
        total_distance.reshape(-1, 1)
    )
    return expit(standardized_distance).ravel()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-root", type=Path, default=Path("features"))
    parser.add_argument("--backbone", default="biomedclip")
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--prevalences", nargs="+", type=float,
        default=list(PREVALENCES),
    )
    parser.add_argument(
        "--save-dir", type=Path,
        default=Path("results") / "results_prevalence_msde_distance",
    )
    args = parser.parse_args()

    datasets = DATASETS if args.datasets == ["all"] else args.datasets
    unknown = [name for name in datasets if name not in DATASETS]
    if unknown:
        raise ValueError(f"Unknown datasets: {unknown}")
    if args.repeats < 1:
        raise ValueError("--repeats must be at least 1")
    if any(not 0.0 < value < 1.0 for value in args.prevalences):
        raise ValueError("Prevalences must be between 0 and 1")

    rows = []
    for dataset in tqdm(datasets, desc="Datasets", unit="dataset"):
        feature_dir = args.feature_root / dataset / args.backbone
        if not feature_dir.exists():
            print(f"[SKIP] missing feature directory: {feature_dir}")
            continue

        train_x, train_y, test_x, test_y, test_names = load_features(feature_dir)
        train_normal = train_x[train_y == 0]
        scaler = StandardScaler().fit(train_normal)
        test_scaled = scaler.transform(test_x)

        for requested_prevalence in tqdm(
            args.prevalences,
            desc=dataset,
            unit="prevalence",
            leave=False,
        ):
            for repeat in range(args.repeats):
                condition_seed = args.seed + repeat
                cohort_x, cohort_y, cohort_names, selected_indices, actual_prevalence = build_cohort(
                    test_scaled,
                    test_y,
                    test_names,
                    requested_prevalence,
                    condition_seed,
                )

                started = time.perf_counter()
                scores = distance_scores(cohort_x)
                runtime = time.perf_counter() - started
                metrics = compute_metrics(cohort_y, scores)

                condition = f"p{int(round(requested_prevalence * 100)):02d}"
                run_dir = args.save_dir / condition / dataset / f"repeat_{repeat}"
                run_dir.mkdir(parents=True, exist_ok=True)
                pd.DataFrame({
                    "name": cohort_names,
                    "label": cohort_y,
                    "score": scores,
                    "original_test_index": selected_indices,
                }).to_csv(run_dir / "test_scores.csv", index=False)
                np.save(run_dir / "selected_test_indices.npy", selected_indices)

                result = {
                    "method": "MSDE-distance",
                    "experiment": "test_prevalence_msde_distance",
                    "condition": condition,
                    "requested_prevalence": requested_prevalence,
                    "actual_prevalence": actual_prevalence,
                    "dataset": dataset,
                    "backbone": args.backbone,
                    "seed": condition_seed,
                    "repeat": repeat,
                    "n_test_samples": int(len(cohort_y)),
                    "n_normal": int(np.sum(cohort_y == 0)),
                    "n_anomalies": int(np.sum(cohort_y == 1)),
                    "runtime_seconds": runtime,
                    "runtime_scope": "feature_detector_only",
                    **metrics,
                }
                with (run_dir / "metrics.json").open("w", encoding="utf-8") as handle:
                    json.dump(result, handle, indent=2)
                rows.append(result)
                print(
                    f"[{dataset}] {condition} repeat={repeat}: "
                    f"n={len(cohort_y)} AUC={metrics['auc']:.5f} "
                    f"AP={metrics['ap']:.5f} P@N={metrics['precision_at_n']:.5f}"
                )

    args.save_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(args.save_dir / "all_results.csv", index=False)

    if not frame.empty:
        frame.groupby(["dataset", "condition"]).agg(
            requested_prevalence=("requested_prevalence", "first"),
            actual_prevalence_mean=("actual_prevalence", "mean"),
            n_test_samples=("n_test_samples", "first"),
            auc_mean=("auc", "mean"),
            auc_std=("auc", "std"),
            ap_mean=("ap", "mean"),
            ap_std=("ap", "std"),
            precision_at_n_mean=("precision_at_n", "mean"),
            precision_at_n_std=("precision_at_n", "std"),
            runtime_mean_seconds=("runtime_seconds", "mean"),
        ).reset_index().to_csv(
            args.save_dir / "summary_by_dataset.csv", index=False
        )
        frame.groupby("condition").agg(
            requested_prevalence=("requested_prevalence", "first"),
            actual_prevalence_mean=("actual_prevalence", "mean"),
            auc_mean=("auc", "mean"),
            auc_std=("auc", "std"),
            ap_mean=("ap", "mean"),
            ap_std=("ap", "std"),
            precision_at_n_mean=("precision_at_n", "mean"),
            precision_at_n_std=("precision_at_n", "std"),
        ).reset_index().to_csv(args.save_dir / "summary_overall.csv", index=False)

    with (args.save_dir / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "datasets": datasets,
                "backbone": args.backbone,
                "prevalences": args.prevalences,
                "repeats": args.repeats,
                "seed": args.seed,
                "msde_distance_k": MSDE_DISTANCE_K,
                "msde_distance_learning_rate": MSDE_DISTANCE_LR,
                "msde_distance_max_iters": MSDE_DISTANCE_MAX_ITERS,
                "msde_distance_shift_threshold": MSDE_DISTANCE_SHIFT_THRESH,
                "msde_distance_nbd_threshold": MSDE_DISTANCE_NBD_THRESHOLD,
                "normal_test_images_always_included": True,
            },
            handle,
            indent=2,
        )

    print(f"\nSaved results to {args.save_dir.resolve()}")


if __name__ == "__main__":
    main()
