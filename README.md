# Solar filament course project

Native 2048 × 2048 solar images → boundary-aware extension → Gaussian smoothing
→ CLAHE → black-hat → processed intensity + x/y → clustering → evaluation.
There is no image downsampling. Original data is never changed.

## Fixed image sets and practical experiment size

The supplied `splits/course_v1/` contains:

- `development_images.txt`: **50 physical training images** for parameter tuning.
- `evaluation_images.txt`: **200 different training images** for evaluation.
- `plan.json`: those exact lists, annotation hash, settings and seeds. This is what
  the code reads on every run; the text files are human-readable copies.
- `tasks.json`: every candidate/seed combination.
- `selection_summary.json`: temporal coverage of the selection.

Images from the same observation month stay on the same side of the split.
Sampling covers multiple months and years without using annotation labels.
“Representative” means temporal coverage; it is not a guarantee of morphology or
category balance. All records for a physical image stay together. The other 457
training images are unused. Nothing is copied out of the raw dataset.

Do not edit or regenerate the plan between tasks. Copy the whole `splits/course_v1`
folder to Linux with the project. All seeds and algorithms read the same 50 or 200
filenames. Deleting earlier experiments did not make this dataset unseen: these
results remain exploratory, because prior versions inspected parts of it.

The reduced grid has **24 configurations × 3 seeds = 72 tuning tasks**. Each task
processes 50 images. Selection freezes one setting per algorithm. Evaluation has
**3 selected algorithms × 3 seeds = 9 tasks**, each processing the same 200 images.
No evaluation scores are used to choose hyperparameters.

## Setup on Linux (no Slurm)

Use Python 3.11+. Copy the current project code and `splits/` to your Linux server.
Stop an old experiment before replacing code it might still be using. Keep old
outputs separate; the new runner must not mix old 570-image plans with this plan.

From the project root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,tracking]'
python -m pytest -q

# REPLACE THIS with your extracted dataset root, not train_images or the ZIP.
export DATASET=/YOUR/PATH/MAGFiLO_1.0_Kaggle_2026
export PLAN=splits/course_v1/plan.json
export STUDY=runs/course50_200
```

The dataset root must contain `train/train_images/` and
`train/MAGFiLO_1.0_Annotations_kaggle2026_train.json`.
Use an existing virtual environment if it is already installed.

## W&B login: paste the key at the hidden prompt

Use a fresh W&B API key. A key visible in a shared screenshot should be revoked.
Never put a key in a Python file, JSON configuration, command-line argument or Git.
The SDK reads `WANDB_API_KEY` directly from the process environment.

```bash
export WANDB_PROJECT=solar-filament-course
# REPLACE with your W&B username or team/workspace entity (not the project name).
export WANDB_ENTITY=YOUR_WANDB_TEAM_OR_USERNAME
export WANDB_MODE=online

# Paste your new API key when this prompts. Typing/pasting will not be displayed.
read -r -s -p "Paste your NEW W&B API key, then press Enter: " WANDB_API_KEY
printf '\n'
export WANDB_API_KEY
```

Do not paste your key into this README or chat. Do not run `echo $WANDB_API_KEY`.
W&B SDK 0.31 supports the current CoreWeave Forge service. No server URL override
is needed for the standard hosted service. See the official
[SDK release notes](https://github.com/wandb/wandb/releases/tag/v0.31.0).

W&B logs one run per candidate and seed: configuration, per-image IoU/Dice/
precision/recall, final averages, runtime, cluster counts, fitting counts, an
example image, and result files. Collection logs the configuration comparison
as a table, including seed variability. Group runs by the plan ID and compare
`mean/iou`, filtering `job_type` to development or evaluation. The per-image
curves show different images, not training epochs. The local CSVs remain the
source for parameter selection; the dashboard does not choose the winner.

If the server has no internet, use `export WANDB_MODE=offline`. No API key is
required until syncing. After a run, the SDK prints the exact `wandb sync PATH`
command. Upload its offline run directory from a machine with internet and valid
login. `export WANDB_MODE=disabled` turns tracking off completely. Keep the mode
consistent within a study. Online login has to be verified with your own account.

## Run tuning, select parameters, then evaluate

Run these in order from the project root. No scheduler is required:

```bash
# 1. Run all 72 tuning tasks sequentially.
python scripts/run_linux.py --dataset-root "$DATASET" --plan "$PLAN" \
  --output "$STUDY/development"

# 2. After every tuning task succeeds, select and freeze one setting per method.
python scripts/experiment.py collect --plan "$PLAN" \
  --runs "$STUDY/development" --output "$STUDY/selection"

# 3. Run the 9 evaluation tasks using the frozen settings.
python scripts/run_linux.py --dataset-root "$DATASET" --plan "$PLAN" \
  --output "$STUDY/evaluation" --phase evaluation \
  --frozen "$STUDY/selection/frozen.json"

# 4. Summarize evaluation; do not tune against these scores.
python scripts/experiment.py collect --plan "$PLAN" \
  --runs "$STUDY/evaluation" --output "$STUDY/final" --phase evaluation \
  --frozen "$STUDY/selection/frozen.json"
```

The runner runs one task at a time, uses one numerical-library CPU thread per
process, and needs no GPU. Use `tmux new -s filament` **before setup and login**
to keep the session alive when SSH disconnects. Detach with Ctrl+B then D;
reconnect with `tmux attach -t filament`.

Progress is saved in `task_000.log`, `task_001.log`, etc. For example:

```bash
tail -f "$STUDY/development/task_000.log"
```

Rerunning the same runner command skips verified completed tasks. It stops on an
incomplete/failed task rather than overwriting it. Read that log, move only its
`task_NNN` folder outside the run folder, then rerun; it repeats that task from
image 1. Keep the same code, plan and tracking mode. A lock prevents simultaneous
runners in the same directory. Collection refuses incomplete or inconsistent
results. Collection outputs must be new directories; do not rerun a completed
collection stage unnecessarily.

## Parameters and limitations

| Parameter | Values |
|---|---|
| K-means / Ward clusters | 2, 3, 5 |
| DBSCAN epsilon | 0.02, 0.05, 0.1 |
| DBSCAN min_samples | 10, 25 |
| Spatial weight | 0, 0.15 |
| Seeds | 2026, 2027, 2028 |

Boundary margin is fixed at **0** for this smaller search: no inner ring is
arbitrarily removed. Preprocessing is fixed: Gaussian sigma 1, CLAHE clip 2,
8×8 tile grid, 31×31 elliptical black-hat kernel. Outside intensities are extended
before Gaussian and re-extended after CLAHE. Natural limb darkening may still
produce errors; review the figures. Features are exactly `[response/255, w*x/(W-1),
w*y/(H-1)]`. Epsilon is in weighted feature space, not image pixels.

K-means uses all eligible pixels, k-means++ initialization, 10 starts, maximum
300 iterations and tolerance 1e-4. Ward fits **3,000 sampled native pixels** and
assigns remaining pixels to the nearest cluster mean. DBSCAN fits **10,000 sampled
native pixels**, extending labels from the nearest core within epsilon and marking
other pixels as noise. These are explicit sampled extensions; exact all-pixel
Ward can require tens of terabytes. All predictions and annotations stay at native
resolution. Resource caps reject excessive fits rather than silently sampling.
Different fitting budgets limit algorithm-only comparisons.

The foreground cluster has the highest mean processed intensity, without using
annotations. Scores are computed per annotation record, averaged within physical
images, then over images and seeds. Excluded foreground remains false negatives.
The selected setting maximizes mean development IoU. Seed standard deviation is
not a confidence interval. Fewer than two clusters is flagged as degenerate.

## Main files

```text
configs/research.json       Settings used to generate the supplied fixed plan
splits/course_v1/           Fixed image lists and immutable experiment plan
src/filament_mining/        Loading, processing, clustering, sampling, tracking
scripts/run_linux.py       Sequential resumable Linux runner
scripts/experiment.py      Prepare / run one task / collect results
scripts/hpc_task.sh         Optional single-task diagnostic wrapper; no scheduler
tests/                    Synthetic pipeline and workflow tests
data/raw/                 Original dataset, excluded from Git
Paper/                    Preserved paper draft
runs/                     Local/HPC output and W&B caches, excluded from Git
```

The supplied plan can be reproduced once in a **new** directory with:

```bash
python scripts/experiment.py prepare --dataset-root "$DATASET" \
  --config configs/research.json --output runs/reproduced_plan
```

This should reproduce the same lists for the same dataset and settings. Use one
plan for a whole study. No local tuning or final performance claims are provided
for this new 50/200 study; run it on Linux and inspect its results.

## Fill the four remaining preprocessing-comparison rows

The supplied `splits/ablations_v1/plan.json` reuses exactly the 50 development
images, 200 evaluation images, seeds and clustering grid of `course_v1`.
It adds original, Gaussian-only, CLAHE-only and black-hat-only as independent
inputs. The original row uses untouched pixel values within the common disk;
filtered rows use boundary extension. The combined-pipeline row is already done.
None of these four rows secretly includes the combined sequence. Darkest-cluster
selection is used for original/Gaussian/CLAHE; brightest-cluster selection is
used for black-hat. No annotations choose a foreground cluster.

Each variant has 24 candidate configurations × 3 seeds: **288 tuning tasks**
total. Selection freezes one candidate per variant AND algorithm (12 winners).
Evaluation then runs **36 tasks**. Clustering fitting budgets, preprocessing
settings and native resolution are unchanged. These are additional exploratory
comparisons after earlier evaluation inspection, not a new untouched test.

After transferring the updated code and splits to Linux, use your existing
DATASET and W&B environment variables. Keep previous study directories unchanged:

```bash
export ABLATION_PLAN=splits/ablations_v1/plan.json
export ABLATION_STUDY=runs/preprocessing_ablation

python scripts/run_linux.py --dataset-root "$DATASET" --plan "$ABLATION_PLAN" \
  --output "$ABLATION_STUDY/development"

python scripts/experiment.py collect --plan "$ABLATION_PLAN" \
  --runs "$ABLATION_STUDY/development" --output "$ABLATION_STUDY/selection"

python scripts/run_linux.py --dataset-root "$DATASET" --plan "$ABLATION_PLAN" \
  --output "$ABLATION_STUDY/evaluation" --phase evaluation \
  --frozen "$ABLATION_STUDY/selection/frozen.json"

python scripts/experiment.py collect --plan "$ABLATION_PLAN" \
  --runs "$ABLATION_STUDY/evaluation" --output "$ABLATION_STUDY/final" \
  --phase evaluation --frozen "$ABLATION_STUDY/selection/frozen.json"
```

Run one command at a time and proceed only after success. The Linux runner
supports task-level resume as before. Do not rerun the original combined study
with these source changes; its completed results remain the combined row.

## Separate images for the paper and presentation

New runs automatically export the first image of each task to
`<task folder>/images/image_01/`. Only stages actually used by that variant are
saved. The existing comparison panel is also retained.

Each folder contains separate PNGs for the original, boundary extension,
applicable Gaussian/CLAHE stages, final clustering input, solar disk, clustering
domain, binary prediction, ground truth, annotation and prediction overlays,
colored cluster labels, and TP/FP/FN error map. For the combined variant, the
final input is Gaussian → CLAHE → black-hat; standalone variants have their own
final input files. Cluster colors are arbitrary IDs, not chirality classes.

Stage PNGs preserve the original resolution and pixel values. Binary masks use
0/255. `14_response_display_only.png` is separately contrast-stretched for
viewing; it is never used for clustering or scoring. Histograms use solar-disk
pixels and are saved as both PNG and CSV. `properties.json` records dimensions,
dtype, intensity statistics, disk fraction, parameters, seeds, image hash,
annotation record, cluster colors and per-record scores. `cluster_labels.npz`
preserves numerical labels (-2 outside the domain, -1 noise/unassigned).

For an already completed task, export one image without rerunning the study:

```bash
python scripts/export_task_images.py --dataset-root "$DATASET" \
  --task runs/course50_200/evaluation/task_000 \
  --output runs/presentation/combined_kmeans
```

Replace `--task` with the actual completed task folder on your HPC. In the
original combined study, task_000 is K-means, task_003 is hierarchical and
task_006 is DBSCAN (first seed). Use a different output folder for each.
Optionally pass `--filename NAME.jpeg` and `--image-id RECORD_ID` to choose an
evaluated image/record; otherwise the first image and its first sorted record
are used. An output folder must be empty. The command checks the image hash and
recreated TP/FP/FN against the saved results before exporting. If they differ,
it fails rather than presenting the images as the original result.

Use the same filename and annotation record across methods for a fair visual
comparison. These exports illustrate the results; the four remaining table
rows still require the HPC tuning and evaluation commands above.

## Gaussian → CLAHE comparison

This additional exploratory experiment uses boundary extension → Gaussian →
CLAHE, without black-hat. Features remain processed intensity and weighted x/y
position. The lowest mean-intensity cluster is foreground. It reuses the same
50 development images, 200 evaluation images, three seeds and clustering grid:
24 candidates, 72 tuning tasks and 9 evaluation tasks. Previous runs stay intact.
Separate stage images and properties are exported automatically as above.

On Linux, with the dataset and W&B environment already configured, run each
command after the preceding one succeeds:

```bash
export PLAN="splits/gaussian_clahe_v1/plan.json"
export STUDY="runs/gaussian_clahe"

python scripts/run_linux.py --dataset-root "$DATASET" --plan "$PLAN" \
  --output "$STUDY/development"

python scripts/experiment.py collect --plan "$PLAN" \
  --runs "$STUDY/development" --output "$STUDY/selection"

python scripts/run_linux.py --dataset-root "$DATASET" --plan "$PLAN" \
  --output "$STUDY/evaluation" --phase evaluation \
  --frozen "$STUDY/selection/frozen.json"

python scripts/experiment.py collect --plan "$PLAN" \
  --runs "$STUDY/evaluation" --output "$STUDY/final" --phase evaluation \
  --frozen "$STUDY/selection/frozen.json"
```

The final summary supplies the new Gaussian → CLAHE table row. Do not select
parameters from evaluation scores. These results do not yet exist; run on HPC.
