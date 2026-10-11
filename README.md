# Solar Filament Segmentation 2026 — Stage 1

Graduate Data Mining project: understand the official [MAGFiLO competition dataset](https://www.kaggle.com/competitions/filament-segmentation-2026/data) before choosing methods. No preprocessing, clustering, learning, or submissions are implemented.

## Install and run

Run from the project root. Python 3.11+ is required; this run used Python 3.14.5.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e '.[dev]'
python -m pytest -q

# All JSON metadata; decode five images per split and masks for three records.
python scripts/inspect_dataset.py --dataset-root data/raw/MAGFiLO_1.0_Kaggle_2026 --output reports/stage1_sample --sample-size 5 --check-masks --mask-records 3 --seed 2026

# Check every physical image, keeping mask checks sampled.
python scripts/inspect_dataset.py --dataset-root data/raw/MAGFiLO_1.0_Kaggle_2026 --output reports/stage1_full --sample-size 0 --check-masks --mask-records 3 --seed 2026

# Three reproducible physical training images, one COCO record each.
python scripts/visualize_samples.py --dataset-root data/raw/MAGFiLO_1.0_Kaggle_2026 --output reports/figures --sample-size 3 --seed 2026
```

Use `--annotations path/to/training.json` to override the annotation path. Both scripts accept `--help`. Output must be outside raw data. A nonzero inspection exit status means reported issues; malformed schemas or duplicate IDs raise an explicit error. Sample limits affect image/mask decoding, not JSON counts. Zero inspection sample limits mean all images/records. To check every mask explicitly, use `--check-masks --mask-records 0` (completed in the Stage 1 review follow-up).

On a restricted headless machine, give Matplotlib a writable cache if needed: `MPLCONFIGDIR=/tmp/filament-matplotlib python scripts/visualize_samples.py ...`. This affects plotting cache only, not the data.

Direct dependencies are pinned in `requirements.txt`; the installed transitive versions are recorded in `reports/environment.txt`. `pyproject.toml` declares the installable package and compatible minimum dependencies. NumPy and Pillow image arrays are loaded one file at a time. The small annotation JSON and metadata indexes are kept in memory; the image dataset is not.

## Modules

| Module | Responsibility |
|---|---|
| `dataset.py` | Build deterministic filename-to-path indexes; reject ambiguous physical names; load and validate one grayscale JPEG as a NumPy uint8 array. |
| `annotations.py` | Validate/index original COCO records and categories, report broken references, retain repeated filename groups, decode polygon and standard RLE masks. |
| `exploration.py` | Shared CLI setup, deterministic sampling, streaming checks, CSV/JSON reports, and output-directory protection. |
| `visualization.py` | Original image, decoded mask outlines, numbered instance colors, intensity histogram, and area distributions. |

`preprocessing.py` and `clustering.py` are deliberately deferred, rather than created as empty placeholders. The original inventory script is preserved as `scripts/inventory_raw_archive.py`; its original reports remain unchanged.

## Data identity and mask conventions

Physical JPEGs, COCO image records, and annotation instances are different units:

- 707 training JPEGs, 180 test JPEGs; all 2048 × 2048 grayscale uint8.
- 1,154 COCO image records refer to the 707 training JPEGs. IDs are strings such as `040301-20140609195854Bh`; annotations refer to the complete string ID.
- 8,199 annotations retain their original UUID, image ID, category ID and metadata.
- 296 filenames have multiple COCO records: 145 have two and 151 have three. The remaining 411 have one.

All actual training segmentations are lists of COCO polygons, not RLE objects. Polygon coordinates are `(x, y)`; array masks use `[y, x]`. `pycocotools` rasterizes at the native record dimensions. Synthetic nonsquare-image tests check orientation and placement. Standard compressed/uncompressed RLE support is also tested, but no downloaded annotation uses it.

Annotations from separate image records are never merged into a training target or plot. The per-physical-image CSV sums counts across records for auditing only. Figure sampling selects physical filenames with seed 2026 and then the lexicographically first record ID per filename; `provenance.json` lists all alternate records and maps each plotted instance number to its original annotation ID. In the colored display only, later instances cover earlier instances where masks overlap; original masks and annotation records are unchanged. No test annotations are read.

## Reports and findings

See [Stage 1 findings](reports/stage1_findings.md) and [full inspection JSON](reports/stage1_full/summary.json).

Each inspection output directory contains:

- `summary.json`: scope, seed, totals, categories, repeats, area statistics, and issues.
- `image_records.csv`: count per COCO image record.
- `physical_images.csv`: training filenames, constituent record IDs, and counts across those records.
- `image_checks.csv`: split, filename, dimensions, dtype, intensity extrema, and any read errors for checked files.
- `annotations.csv`: original IDs, category, stored area, sampled decoded area/difference/errors. Blank decoded fields mean not checked.
- `area_histogram.csv`: area bins and counts; the final bin includes its upper edge.
- `run.log`: captured console summary for the checked-in runs.

The JSON defines Left, Right, Unidentifiable, and Ambiguous categories; Ambiguous has zero annotation instances. Stored areas range from 9 to 37,739 pixels², with median 1,228. Full image checks found no corrupt files, missing filenames, dimension/type mismatches, or broken annotation references. The initial run checked seventeen masks. The review follow-up decoded all 8,199 masks successfully, with exact stored-area agreement and no reported issues. See [review follow-up](reports/stage1_review_followup.md) and `reports/stage1_masks_full/summary.json`.

The raw ZIP and dataset are ignored by Git, as are environments, credentials, caches, and common large intermediate outputs. The Stage 1 implementation is present in commit `4f74ec9`. The review follow-up remains uncommitted; no commit or push was performed during that follow-up.

## Original download

The dataset is already present. The initial download used official Kaggle CLI 2.2.4:

```sh
kaggle auth login
kaggle competitions download -c filament-segmentation-2026 -p data/raw
```

Authenticate in the browser; never paste credentials into code or chat. The archive was integrity-checked and extracted under `data/raw/`. Current SHA-256 values for all 889 raw files match the original manifest. See `reports/raw_integrity.json` and the preserved `reports/dataset_manifest.json`.
