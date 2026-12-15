# medi-msde

Mean Shift Density Enhancement for medical-image anomaly detection.

This repository extends the [MedIAnomaly](https://github.com/caiyu6666/MedIAnomaly)
benchmark with a frozen BiomedCLIP feature pipeline and MSDE-based anomaly detectors.
The implementation targets one-class anomaly detection: normal training images are used
to fit the reference model, while test labels are used only to compute evaluation metrics.

The MSDE operation is adapted from the original tabular implementation available at
<https://github.com/rbordoloi/msde>. This repository extends that idea to medical-image
embeddings and integrates it with the MedIAnomaly evaluation protocol.

## Overview

The main method is **MSDE-GDE**:

![MSDE-GDE pipeline](images/pipeline_msde_gde.png)

*A frozen BiomedCLIP encoder embeds the normal training images and the unlabelled
test cohort. Top: the training embeddings are shifted by MSDE and a Gaussian is fitted
in PCA space. Bottom: the whole test cohort is shifted (transductively) and each
shifted embedding is scored by its Mahalanobis distance to that Gaussian. Solid arrows
carry data, dashed arrows fitted parameters; test labels are used only for evaluation.*

1. Extract frozen BiomedCLIP embeddings.
2. Standardise features using normal training statistics.
3. Apply Mean Shift Density Enhancement to normal training embeddings and fit a PCA-256
   Gaussian density estimator.
4. Apply MSDE to the unlabelled test cohort.
5. Score shifted test embeddings with Mahalanobis distance.

The repository also includes MSDE-⁠kNN, an inductive MLP surrogate for scoring
individual images after calibration, controlled detector comparisons, protocol ablations,
test-order sensitivity experiments, and paper-figure scripts.

The benchmark covers RSNA Pneumonia, VinDr-CXR, Brain Tumor, LAG, BraTS2021,
Camelyon16, and ISIC 2018.

## Quick start

To get MSDE-GDE results on one dataset quickly:

```bash
# 1. Create the environment (see Installation for details)
conda create -n medianomaly python=3.10 && conda activate medianomaly
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt

# 2. Download the datasets into ../MedIAnomaly-Data, or set MEDIANOMALY_DATA_ROOT
#    (see "Set the dataset root")

# 3. Extract frozen BiomedCLIP embeddings for one dataset
python extract_features.py --dataset rsna --backbone biomedclip --batch-size 4

# 4. Run MSDE-GDE on the saved embeddings
python run_msde_gde.py --datasets rsna
```

Results are written to `results/results_msde_gde/`. Everything after step 3
runs on the saved embeddings, so it is fast and does not need the raw images again.
Use `--dataset all` / omit `--datasets` to process all seven datasets.

Multi-line commands in this README use bash line continuations (`\`). On the
Windows Anaconda Prompt, put the command on one line or use `^` instead.

## Repository layout

```text
medi-msde/
├── MSDE_gde.py                        # MSDE-GDE core: mean shift + GDE scorer
├── MSDE_distance.py                   # original cumulative-distance MSDE (MSDE-distance)
├── extract_features.py                # frozen BiomedCLIP / ResNet18 / AnatPaste embeddings
├── run_msde_gde.py                    # standalone MSDE-GDE on saved embeddings
├── run_resnet_gde.py                  # ImageNet ResNet18/152 + GDE baselines
├── benchmark.py                       # full comparison against all baselines
├── run_benchmark_folds.py             # repeat the benchmark over folds 1–4, mean ± std
├── benchmark_utils.py                 # shared metrics (AUC, AP, Precision@N) and CSV helpers
├── benchmark_biomedclip_detectors.py  # detector comparison on one BiomedCLIP feature space
├── ablation_msde_protocols.py         # where MSDE is applied (train / test / both)
├── inductive_msde_surrogate.py        # inductive MSDE-MLP surrogate
├── test_order_permutation.py          # test-order sensitivity
├── test_prevalence_sensitivity.py     # low-prevalence test: MSDE-GDE
├── test_prevalence_msde_distance.py   # low-prevalence test: MSDE-distance
├── test_prevalence_msde_mlp.py        # low-prevalence test: MSDE-MLP
├── statistical_test_wilcoxon.py       # paired Wilcoxon tests vs. baselines
├── plot_paper_figures.py              # main paper figures
├── plot_embedding_shift.py            # raw vs. shifted embedding PCA/UMAP plots
├── plot_prevalence_sensitivity.py     # prevalence-sensitivity figure
├── requirements.txt                   # pinned package versions used for the paper
├── images/                            # pipeline diagrams used in this README
├── reconstruction/                    # AE, VAE, MemAE, GANomaly, ... baselines + data loaders
└── ssl/                               # CutPaste / AnatPaste self-supervised baselines
```

`reconstruction/` and `ssl/` contain the inherited baseline implementations used by
the benchmark. `reconstruction/dataloaders/dataload.py` also provides the dataset
loaders used by `extract_features.py` and `run_resnet_gde.py`.

Generated outputs are not tracked by git (see `.gitignore`): `features/`,
`results/`, `benchmark_results/`, and `paper_figures/` are created when you run
the scripts.

### Provenance of baseline code

The `reconstruction/` and `ssl/` directories are derived from the original
[MedIAnomaly repository](https://github.com/caiyu6666/MedIAnomaly). They are included
here so that the benchmark can be reproduced from a single repository; they are not
new implementations introduced by this project. Any local modifications made for
benchmark integration are retained in this copy. The upstream repository is MIT-licensed;
the original attribution and licence terms are preserved in `LICENSE`.

## Installation

The paper results were produced with Python 3.10, PyTorch 2.1.2 and CUDA 11.8.
`requirements.txt` pins the exact version of every other package used. Install
PyTorch first, then the rest:

```bash
conda create -n medianomaly python=3.10
conda activate medianomaly
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

Change the `cu118` part of the PyTorch command to match your GPU and CUDA version.
`requirements.txt` covers everything: MSDE-GDE, BiomedCLIP feature extraction,
the dataset loaders, and the inherited baselines (`reconstruction/`, `ssl/`) that
`benchmark.py` runs (including `tensorboard`, which the CutPaste/AnatPaste code imports).

**Keep `umap-learn`, `pynndescent` and `numba` at the pinned versions** if you want
to reproduce the reported numbers. MSDE-GDE builds an approximate kNN graph with
them, and on identical BiomedCLIP embeddings a different set of versions changed
per-dataset AUC by up to about 0.03 (the overall ranking was unchanged).

## Dataset preparation

Prepare the datasets using the official MedIAnomaly instructions:

<https://github.com/caiyu6666/MedIAnomaly>

The expected dataset root is:

```text
MedIAnomaly-Data/
├── RSNA/
├── VinCXR/
├── BrainTumor/
├── LAG/
├── ISIC2018_Task3/
├── Camelyon16/
└── BraTS2021/
```

The datasets are not redistributed and remain subject to their licences.

### Set the dataset root

No code edits are needed. By default the scripts look for folders **next to the
repository**:

```text
<parent folder>/
├── medi-msde/                 # this repository
├── MedIAnomaly-Data/          # datasets (layout above)
└── Experiment/MedIAnomaly/    # created by the reconstruction baselines
```

If your data or outputs live elsewhere, set environment variables before running
any script:

| Variable | Meaning | Default |
|---|---|---|
| `MEDIANOMALY_DATA_ROOT` | folder containing `RSNA/`, `VinCXR/`, ... | `../MedIAnomaly-Data` |
| `MEDIANOMALY_EXPERIMENT_ROOT` | checkpoints and scores of the reconstruction baselines | `../Experiment/MedIAnomaly` |

```bash
# Linux / macOS
export MEDIANOMALY_DATA_ROOT=/data/MedIAnomaly-Data

# Windows (Anaconda Prompt, current session)
set MEDIANOMALY_DATA_ROOT=D:\data\MedIAnomaly-Data

# Windows (permanent, takes effect in new terminals)
setx MEDIANOMALY_DATA_ROOT D:\data\MedIAnomaly-Data
```

`benchmark.py --reconstruction-root` and `reconstruction/train.py --result-root`
can also override the experiment root for a single run.

## Feature extraction

Extract BiomedCLIP features for all datasets:

```bash
python extract_features.py \
    --dataset all \
    --backbone biomedclip \
    --gpu 0 \
    --batch-size 4 \
    --save-root features
```

Use `--cpu` for CPU inference. Features are saved as:

```text
features/<dataset>/biomedclip/
├── train_features.npy
├── train_labels.npy
├── train_names.npy
├── test_features.npy
├── test_labels.npy
└── test_names.npy
```

The extractor also supports the existing `resnet18` and `anatpaste` backbones, although
the reported MSDE experiments use BiomedCLIP. The `anatpaste` backbone loads a trained
checkpoint from `ssl/two_stage/models/<dataset>/AnatPaste/model.tch`, so train AnatPaste
first. `benchmark.py --methods AnatPaste` saves it under
`results/benchmark_results/two_stage_models/<dataset>/AnatPaste/model.tch` instead;
copy it to the path above before extracting AnatPaste features.

## Main benchmark

Run the complete comparison with fold 0, seed 42, and 100 epochs for the two-stage
baselines:

```bash
python benchmark.py \
    --gpu 0 \
    --datasets all \
    --methods all \
    --include-feature-extraction \
    --feature-batch-size 4 \
    --workers 2 \
    --epochs 100 \
    --output-dir results/benchmark_results \
    --continue-on-error
```

If BiomedCLIP features already exist under `features/`, omit
`--include-feature-extraction`. Results and logs are written to `results/benchmark_results/`.
The benchmark runs methods one after another on a single GPU, so the full run takes
a long time; use `--datasets` and `--methods` to run a subset, for example
`--datasets rsna --methods AE MSDE-GDE-BiomedCLIP`.

The main benchmark contains these methods (names as passed to `--methods`):
`AE`, `AE-Perceptual`, `VAE`, `MemAE`, `GANomaly`, `CutPaste-2Stage`, `AnatPaste`,
`ResNet18-IN`, `ResNet152-IN`, and `MSDE-GDE-BiomedCLIP`.

A single ImageNet ResNet-GDE baseline can also be run on its own:

```bash
python run_resnet_gde.py --dataset rsna --backbone resnet18 --gpu 0 \
    --save-dir results/resnet_gde
```

## Repeated runs (folds 1–4)

In MedIAnomaly a *fold* is an experiment index, not a cross-validation split:
every fold uses the same fixed train/test split from each dataset's `data.json`.
Folds differ only in their random seed. `run_benchmark_folds.py` repeats the main
benchmark with seed `42 + fold` (fold 1 → 43, …, fold 4 → 46) and reports
mean ± std together with the original fold-0 run:

```bash
python run_benchmark_folds.py --gpu 0
```

Each fold is written to its own folder, so the original `benchmark_results/`
(fold 0) is never overwritten:

```text
results/benchmark_folds/
├── fold_1/ ... fold_4/              # same layout as benchmark.py --output-dir
├── all_folds_results.csv            # one row per fold × method × dataset (incl. fold 0)
├── summary_mean_std.csv             # mean/std over folds per method × dataset
└── summary_by_method_mean_std.csv   # mean over datasets, then mean/std over folds
```

The run is resumable: finished method/dataset pairs are skipped, so re-run the same
command after an interruption. Useful options: `--folds 1 2` (subset of folds),
`--methods` / `--datasets` (subset of the benchmark), `--dry-run` (print commands),
and `--aggregate-only` (rebuild the summary tables from finished runs). The
per-method summary only counts folds in which a method finished all datasets.

Methods with frozen encoders (MSDE-GDE, ResNet-GDE) give identical scores across
seeds; the fold-to-fold spread comes from the trained baselines.

## Controlled BiomedCLIP detector comparison

```bash
python benchmark_biomedclip_detectors.py \
    --datasets all \
    --detectors all \
    --backbone biomedclip \
    --seed 42 \
    --save-dir results/results_biomedclip_detectors
```

This evaluates GDE, kNN, LOF, Isolation Forest, OC-SVM, MSDE-reference, MSDE-kNN,
MSDE-distance, and MSDE-GDE on the same saved BiomedCLIP feature space
(detector names: `gde knn lof iforest ocsvm msde-gde msde-distance msde-knn msde-reference`).
MSDE-distance is the original fully unsupervised cumulative-shift score from
`MSDE_distance.py`; it uses only the test embeddings.

## MSDE protocol ablation

```bash
python ablation_msde_protocols.py \
    --datasets all \
    --backbone biomedclip \
    --protocols all \
    --seed 42 \
    --save-dir results/results_msde_ablation
```

The five protocols are no shift, train-only field, shifted train only, shifted test only,
and transductive shifting of both sides.

## Inductive MSDE-MLP surrogate

MSDE-GDE needs the whole test cohort at once. MSDE-MLP removes that requirement so
that new images can be scored one at a time:

![MSDE-MLP pipeline](images/pipeline_msde_mlp.png)

*(a) Calibration, run once: MSDE-GDE scores an unlabelled calibration cohort against
the normal reference from the MSDE-GDE pipeline above ("Figure 1"), and a small MLP
learns to predict those scores from the unshifted, standardised embeddings.
(b) Inference, per image: a new image is embedded, standardised with the calibration
statistics, and scored by the MLP, with no shift and no other test images. No labels
are used at any point.*

Run five random splits with an 80/20 calibration/held-out partition:

```bash
python inductive_msde_surrogate.py \
    --datasets all \
    --splits 5 \
    --teacher-fraction 0.8 \
    --seed 42 \
    --save-dir results/results_inductive_msde_surrogate_5splits
```

The calibration cohort is unlabelled. Held-out images do not enter the MSDE shift or
MLP training. Use `--teacher-fraction 0.5` or `0.3` for the appendix experiments.

## Test-order sensitivity

```bash
python test_order_permutation.py \
    --datasets all \
    --backbone biomedclip \
    --n-permutations 5 \
    --seed 42 \
    --save-dir results/results_order_permutation
```

This evaluates random permutations and label-sorted diagnostic orders for the
transductive method. Labels are used only for constructing the diagnostic orders and
computing final metrics.

## Standalone MSDE-GDE

```bash
python run_msde_gde.py \
    --feature-root features \
    --seed 42 \
    --save-dir results/results_msde_gde
```

All seven datasets run by default; pass `--datasets rsna brain` (etc.) for a subset.
Unlike the other scripts, this one does not accept `all`.

## Low-prevalence sensitivity

These scripts keep every normal test image and subsample abnormal test images to
about 5%, 10%, and 15% prevalence (5 repeats each). Labels are used only to build
the cohorts and compute metrics.

```bash
# MSDE-GDE (transductive)
python test_prevalence_sensitivity.py --datasets all --seed 42 \
    --save-dir results/results_prevalence_sensitivity

# MSDE-distance (original cumulative-distance score)
python test_prevalence_msde_distance.py --datasets all --seed 42 \
    --save-dir results/results_prevalence_msde_distance

# MSDE-MLP: first train the surrogate with a 30/70 calibration/held-out split,
# then re-score its saved held-out predictions at lower prevalence
python inductive_msde_surrogate.py --datasets all --splits 5 \
    --teacher-fraction 0.3 --seed 42 \
    --save-dir results/results_surrogate_30_70
python test_prevalence_msde_mlp.py \
    --run-dir results/results_surrogate_30_70 \
    --save-dir results/results_prevalence_msde_mlp_surrogate_30_70
```

Use `--prevalences 0.05 0.10 0.15` to change the target fractions (MSDE-GDE and
MSDE-distance). The figure is generated with:

```bash
python plot_prevalence_sensitivity.py
```

It reads the three result folders above plus
`results/results_biomedclip_detectors/` (from the detector comparison) and writes
`paper_figures/prevalence_sensitivity.{pdf,png}`.

## Statistical-test table

```bash
python statistical_test_wilcoxon.py \
    --results results/benchmark_results/all_results.csv \
    --output-dir results/statistical_test_results
```

The script reports exact signed-rank p-values, rank sums, and multiple-comparison
correction columns for transparent reporting.

## Paper figures

Generate the main figures from saved result files:

```bash
python plot_paper_figures.py \
    --root-dir . \
    --output-dir paper_figures \
    --include-runtime \
    --include-teacher-fraction
```

Generate raw-versus-shifted embedding visualisations:

```bash
python plot_embedding_shift.py \
    --datasets all \
    --feature-root features \
    --output-dir paper_figures/embedding_shift \
    --max-points 2500 \
    --seed 42
```

The latter creates PCA and UMAP grids, including a readable four-dataset PCA grid.
Labels are used only to color points in these visualisations.

## Reproducibility notes

- The reported benchmark uses fold 0 and seed 42 (fixed MedIAnomaly train/test splits).
  Repeated runs with seeds 43–46 are produced by `run_benchmark_folds.py`.
- MSDE hyperparameters are fixed across all seven datasets and modalities.
- MSDE-GDE is transductive because the test-cohort shift is computed from the unlabelled
  test cohort.
- MSDE-MLP is an inductive surrogate after calibration on an unlabelled cohort.
- Metrics are image-level AUC, AP, and Precision@N.
- Runtime scopes are reported separately because learned baselines include training,
  whereas frozen-feature methods include feature extraction and detector execution.

## Acknowledgements

This work builds on the MedIAnomaly benchmark and related baseline implementations:

- Original tabular MSDE: <https://github.com/rbordoloi/msde>
- MedIAnomaly: <https://github.com/caiyu6666/MedIAnomaly>
- CutPaste: <https://github.com/Runinho/pytorch-cutpaste>
- AnatPaste: <https://github.com/jun-sato/AnatPaste>
- Natural Synthetic Anomalies: <https://github.com/hmsch/natural-synthetic-anomalies>

Please follow the licences and citation requirements of the original datasets and
repositories.

## Citation

```bibtex
@article{kar2026msde,
  title={Improved Anomaly Detection in Medical Images via Mean Shift Density Enhancement},
  author={Kar, Pritam and Lakshmi, Gouri and Bej, Saptarshi},
  journal={arXiv preprint arXiv:2604.19191},
  year={2026},
  doi={10.48550/arXiv.2604.19191}
}
```
