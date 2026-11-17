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
