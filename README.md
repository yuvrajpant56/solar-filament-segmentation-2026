# Comparative Analysis of Image Preprocessing and Unsupervised Learning Techniques for Solar Filament Semantic Segmentation

This project explores the MAGFiLO images and their filament annotations. Stage 1 checks the files, summarizes the dataset, and creates figures. It does not run preprocessing or clustering.

There are 707 training images and 180 test images, each 2048 × 2048 pixels. The training JSON contains 1,154 image records and 8,199 annotations. For these project we will be using 707 training images. 

## Setup

Use Python 3.11 or newer. Run these commands from the project folder:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
```

The extracted dataset should be in `data/raw/MAGFiLO_1.0_Kaggle_2026/`, with `train/` and `test/` inside. To use another location, add `--dataset-root /path/to/dataset` to the commands below.
## Run Stage 1

```sh
# Run the unit tests.
python -m pytest -q

# Inspect metadata and a small sample of images and masks.
python scripts/inspect_dataset.py --output reports/stage1_sample --sample-size 5 --check-masks --mask-records 3 --seed 2026

# Generate three training-image examples with annotations.
python scripts/visualize_samples.py --output reports/figures --sample-size 3 --seed 2026

# Plot brightness histograms using all 707 training images.
python scripts/plot_dataset_histograms.py
```

For a full image and mask check:

```sh
python scripts/inspect_dataset.py --output reports/stage1_masks_full --sample-size 0 --check-masks --mask-records 0 --seed 2026
```

Inspection saves JSON summaries and CSV tables. Sample figures go to `reports/figures/`; their `provenance.json` identifies the annotation records used. Dataset histograms go to `Paper/Fig/`, with supporting numbers in `reports/dataset_histograms/`. Use `--help` on any script for more options.

## File structure

```text
├── data/raw/             Original images and annotation JSON
├── src/filament_mining/  Reusable Stage 1 Python functions
├── scripts/             Commands for inspection and plotting
├── tests/               Small tests for image and annotation loading
├── reports/             Dataset summaries, checks, figures, and provenance
├── Paper/               LaTeX paper, sections, and paper figures
├── pyproject.toml       Package setup and dependencies
├── requirements.txt     Dependency list
└── README.md
```

In `src/filament_mining/`, `dataset.py` loads images, `annotations.py` reads records and decodes masks, `exploration.py` handles inspection helpers, and `visualization.py` makes plots.

The report folders keep the small inspection (`stage1_sample`), full image check (`stage1_full`), full mask check (`stage1_masks_full`), sample figures (`figures`), one-image overlay (`single_annotation`), and training histograms (`dataset_histograms`). The findings are summarized in `reports/stage1_findings.md` and `reports/stage1_review_followup.md`.
