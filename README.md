# Solar filament clustering — native-resolution rebuild

This replaces the earlier exploratory experiments. Original data and the paper
are preserved; old experiment scripts and result directories have been removed.
Their removal does not erase Git history or make previously inspected data an
independent test set. No new scientific result is claimed yet.

## The pipeline

Every image stays **2048 × 2048** throughout:

1. Estimate the solar disk with Otsu thresholding and a filled outer contour.
2. Extend nearest in-disk intensities into the exterior to avoid a black-background
   discontinuity in local filters. This does not correct natural limb darkening.
3. Gaussian smoothing → CLAHE → black-hat filtering, in that order. Re-extend
   outside intensities after CLAHE before applying black-hat.
4. Extract exactly three features at every eligible native pixel:
   `[black_hat / 255, spatial_weight * x / (width-1), spatial_weight * y / (height-1)]`.
5. Cluster with K-means, Ward hierarchical clustering, or DBSCAN. The cluster with
   the highest mean processed intensity is the filament candidate. No annotations
   are used for clustering, disk estimation, or cluster-label selection.
6. Score native masks separately against every COCO record. Scores include excluded
   filament pixels as false negatives. Average records within each physical image,
   then images, then random seeds. Report IoU, Dice, precision, recall and seed SD.

A boundary margin of 0 or 8 native pixels is tested, not assumed beneficial.
Annotations removed by that margin are counted and penalized. A disk mask is still
an estimate: inspect the saved figures for failures and residual edge artifacts.

## Install

Use Python 3.11+ on your local computer or HPC:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest -q
```

## Resource choices — explicit, not hidden

Preprocessing, feature extraction, prediction and evaluation are always native
resolution. **Fitting** defaults in `configs/research.json` are different:

| Algorithm | Fit | Assignment of remaining pixels |
|---|---|---|
| K-means | Every eligible pixel, standard Lloyd K-means | Nearest center |
| Ward hierarchical | 3,000 sampled native pixels | Nearest sampled-cluster mean |
| DBSCAN | 10,000 sampled native pixels | Nearest core point within epsilon; otherwise noise |

The latter two are explicitly sampled extensions, not exact all-pixel algorithms.
A pairwise distance array alone for three million pixels takes about 36 TB in
condensed float64 form. Standard Ward fitting at that scale is not a practical
HPC default. DBSCAN also has potentially quadratic memory use.

`fit_pixels: 0` requests a full fit; resource caps reject excessive Ward/DBSCAN
fits instead of silently subsampling. Change caps only after assessing available
memory. For a matched-fitting comparison, set all three fitting budgets to 3,000
in a separate config and prepare a separate plan. Fitting-budget differences limit
claims about which algorithm itself is better. No MiniBatch K-means or downsampling
is used. Runtime and peak memory for full dataset jobs must be measured in a pilot.

## Parameter-selection experiment

The preregistered grid is in `configs/research.json`:

- K-means / Ward: clusters **2, 3, 5**.
- K-means: k-means++ initialization, **10 starts**, **300 iterations**, tolerance **1e-4**.
- Ward: Euclidean distance and Ward linkage.
- DBSCAN: epsilon **0.02, 0.05, 0.1**, minimum samples **10, 25**, Euclidean distance.
- Spatial weight: **0, 0.15**; inner boundary margin: **0, 8** pixels.
- Seeds: **2026, 2027, 2028**. Each filename has a stable derived seed.
- Fixed preprocessing: Gaussian sigma **1**, CLAHE clip **2**, tile grid **8×8**,
  elliptical black-hat kernel **31×31 native pixels**.

This is 48 configurations and 144 development tasks. Each task processes its
images sequentially, one at a time. Each fits a separate clustering per image.
Epsilon is a distance in the weighted three-dimensional feature space, not pixels.

Images from the same observation month stay in the same partition. Approximately
20% of months are held out. The highest development mean IoU selects **one
configuration per algorithm**. Seed SD is a stability measure, not a confidence
interval. Do not change parameters after looking at evaluation results. Since this
project has already inspected this dataset, the new split is exploratory;
independent new observations would be needed for a genuinely untouched final test.

## Run on HPC

Run from the project root in an allocated CPU job. Replace `DATASET` below with
its extracted root, which contains `train/train_images/` and the training JSON.
Use a new run directory outside raw data. Scheduler account/partition settings
must come from your HPC site.

```bash
export DATASET=/YOUR/PATH/MAGFiLO_1.0_Kaggle_2026
python scripts/experiment.py prepare --dataset-root "$DATASET" --output runs/plan
```

The plan records exact filenames, annotation hash, parameter grid and seeds. Keep
it unchanged. By default, all development images are used. For a timing pilot,
prepare a separate plan using `--dev-count 2` and a different output directory;
do not mistake its results for the full study.

Run development task IDs **0 through 143**, each exactly once:

```bash
bash scripts/hpc_task.sh "$DATASET" runs/plan/plan.json runs/development 0
```

For Slurm, a template submission is below. Add your site's account/partition and
set memory/time after a timing pilot; the values below are starting requests, not
measured requirements. `%4` limits simultaneous jobs. Activate your environment
before submission and keep the working directory at the project root.

```bash
sbatch --array=0-143%4 --cpus-per-task=1 --mem=16G --time=12:00:00 \
  --wrap='bash scripts/hpc_task.sh "$DATASET" runs/plan/plan.json runs/development "$SLURM_ARRAY_TASK_ID"'
```

Only after **all tasks succeed**, aggregate and freeze:

```bash
python scripts/experiment.py collect --plan runs/plan/plan.json \
  --runs runs/development --output runs/selection
```

Then run evaluation task IDs **0 through 8** (three frozen algorithms × three seeds):

```bash
bash scripts/hpc_task.sh "$DATASET" runs/plan/plan.json runs/evaluation 0 runs/selection/frozen.json
```

Use an analogous Slurm array `0-8` with the frozen-file argument, then summarize:

```bash
python scripts/experiment.py collect --plan runs/plan/plan.json \
  --runs runs/evaluation --output runs/final --phase evaluation \
  --frozen runs/selection/frozen.json
```

Failed tasks leave an explicit failed manifest. Keep the failed log, move that
failed task directory aside, and rerun the same task ID with the same plan. Do not
include the archived failure in the collection directory. Collection rejects
missing tasks, duplicate records, incomplete image coverage and changed settings.

## Files

```text
configs/research.json       Preprocessing settings and parameter grid
src/filament_mining/
    data.py                Read-only images and separate annotation records
    preprocessing.py       Boundary handling, sequential filters, three features
    clustering.py          Explicit fitting policies and segmentation metrics
    experiment.py          Plans, task execution, aggregation and frozen selection
scripts/experiment.py      Command-line entry point
scripts/hpc_task.sh         CPU task wrapper
tests/                    Synthetic correctness and workflow tests
data/raw/                 Original dataset (ignored by Git)
Paper/                    Existing paper and preserved illustrative figures
runs/                     New HPC outputs (ignored by Git)
```

Each task saves configuration, software versions, image hashes, fitting counts,
per-record metrics, runtime and one example figure. Raw data is never modified.
The paper is preserved as a historical draft; it has not been rewritten to claim
results from this new pipeline.
