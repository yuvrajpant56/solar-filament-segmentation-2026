# Comparative Analysis of Image Preprocessing and Unsupervised Learning Techniques for Solar Filament Semantic Segmentation

A course project comparing K-means, hierarchical clustering (Ward), and DBSCAN on MAGFiLO solar images, with different preprocessing methods.

## Setup

Use Python 3.11+ on Linux or macOS. Run these commands from the project root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest -q
```

Dependencies include NumPy, SciPy, OpenCV, scikit-learn, Pillow, pycocotools, and Matplotlib. Versions are defined in `pyproject.toml`. Experiments run on CPU; no GPU or Slurm is required.

## Dataset

Download MAGFiLO from the [Kaggle competition](https://www.kaggle.com/competitions/filament-segmentation-2026/data), signing in and accepting the competition rules if required. Extract it under `data/raw/`:

```text
data/raw/MAGFiLO_1.0_Kaggle_2026/
├── train/
│   ├── train_images/
│   └── MAGFiLO_1.0_Annotations_kaggle2026_train.json
└── test/
```

Set the path to the extracted dataset root, not the image folder:

```bash
export DATASET="data/raw/MAGFiLO_1.0_Kaggle_2026"
```

Replace this path if your dataset is elsewhere. The dataset has 707 training and 180 test images at 2048 × 2048 pixels. Experiments use only training images. Raw data is excluded from Git and is never modified.

## Reproduce the experiments

The saved plans use **50 development images**, **200 separate evaluation images**, and **three seeds: 2026, 2027, 2028**. Development and evaluation use different observation months. Parameters are selected using development IoU and then frozen for evaluation.

Choose a plan and a new output folder:

| Experiment | Plan | Suggested output folder |
|---|---|---|
| Gaussian → CLAHE → black-hat | `splits/course_v1/plan.json` | `runs/reproduce_combined` |
| Original, Gaussian-only, CLAHE-only, black-hat-only | `splits/ablations_v1/plan.json` | `runs/reproduce_ablations` |
| Gaussian → CLAHE | `splits/gaussian_clahe_v1/plan.json` | `runs/reproduce_gaussian_clahe` |

For example:

```bash
export PLAN="splits/course_v1/plan.json"
export STUDY="runs/reproduce_combined"
export WANDB_MODE=disabled

# 1. Tune parameters on the development images.
python scripts/run_linux.py --dataset-root "$DATASET" --plan "$PLAN" \
  --output "$STUDY/development"

# 2. Select and freeze the best settings.
python scripts/experiment.py collect --plan "$PLAN" \
  --runs "$STUDY/development" --output "$STUDY/selection"

# 3. Evaluate the frozen settings.
python scripts/run_linux.py --dataset-root "$DATASET" --plan "$PLAN" \
  --output "$STUDY/evaluation" --phase evaluation \
  --frozen "$STUDY/selection/frozen.json"

# 4. Summarize IoU, Dice, precision, and recall.
python scripts/experiment.py collect --plan "$PLAN" \
  --runs "$STUDY/evaluation" --output "$STUDY/final" --phase evaluation \
  --frozen "$STUDY/selection/frozen.json"
```

Run each command after the previous one succeeds. Repeat with the other two plans to reproduce all six preprocessing comparisons. Keep the saved plans unchanged. The runner skips verified completed tasks; collection requires a new output directory. On a remote server, use `tmux` to keep long runs active after disconnecting.

Results are saved in `$STUDY/final/summary.json`. Evaluation task folders contain `metrics.csv` and sample figures under `images/image_01/`. Existing reference results are in `runs/course50_200/`, `runs/preprocessing_ablation/`, and `runs/gaussian_clahe/`.

## Configurations

`configs/research.json` defines the search settings; each saved `plan.json` contains the settings actually used by its experiment.

| Setting | Values |
|---|---|
| K-means and Ward cluster counts | 2, 3, 5 |
| DBSCAN `eps` / `min_samples` | 0.02, 0.05, 0.1 / 10, 25 |
| Spatial feature weight | 0, 0.15 |
| Gaussian / CLAHE / black-hat | σ = 1; clip = 2, tiles = 8 × 8; kernel = 31 × 31 |

Features are processed intensity and weighted pixel coordinates. K-means fits all eligible pixels; Ward fits 3,000 sampled pixels and DBSCAN fits 10,000, then extends labels to the remaining pixels. Images and output masks stay at native resolution. Foreground is the darkest cluster for intensity-based variants and the brightest for black-hat variants.

### Optional W&B tracking

Before running the experiments, install tracking support and enter your key at the hidden prompt (works in Bash and Zsh):

```bash
python -m pip install -e '.[tracking]'
export WANDB_PROJECT=solar-filament-course
export WANDB_ENTITY="YOUR_USERNAME_OR_TEAM"
export WANDB_MODE=online
printf 'W&B API key: '
read -r -s WANDB_API_KEY
printf '\n'
export WANDB_API_KEY
```

Keep the key out of files and Git. Use `WANDB_MODE=offline` to log without internet or `disabled` to turn tracking off.

## File inventory

| Path | Contents |
|---|---|
| `src/filament_mining/` | Dataset loading, preprocessing, clustering, evaluation, and tracking |
| `scripts/` | Experiment runner, result collection, plan creation, and image export |
| `configs/` | Parameter search settings |
| `splits/` | Fixed image lists and experiment plans |
| `tests/` | Synthetic tests for the pipeline and experiment workflow |
| `data/raw/` | Downloaded dataset (not committed) |
| `runs/` | Experiment outputs, selected settings, metrics, and sample images |
| `reports/` | Analysis reports, presentation figures, and plotting scripts |
| `Paper/` | LaTeX paper and figures |
| `pyproject.toml`, `requirements.txt` | Package setup and dependencies |
