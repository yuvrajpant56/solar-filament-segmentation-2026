# Official dataset inventory

Downloaded using authenticated Kaggle CLI 2.2.4 on October 10, 2026.
Source: https://www.kaggle.com/competitions/filament-segmentation-2026/data

```text
data/raw/
├── filament-segmentation-2026.zip
└── MAGFiLO_1.0_Kaggle_2026/
    ├── train/
    │   ├── train_images/                          # 707 .jpeg files
    │   └── MAGFiLO_1.0_Annotations_kaggle2026_train.json
    └── test/
        └── test_images/                           # 180 .jpeg files
```

| Contents | Exact bytes |
|---|---:|
| Original ZIP | 703,574,877 |
| Training images | 559,371,017 |
| Training annotations JSON | 48,616,700 |
| Test images | 142,985,911 |
| Extracted dataset | 750,973,628 |
| ZIP plus extracted dataset | 1,454,548,505 |

All 887 images were successfully decoded and are 2048 × 2048, 8-bit grayscale (Pillow mode `L`), JPEG format. The archive has 888 files, passed its CRC integrity check, and was extracted without modifying image or annotation contents. There is one annotation JSON and no test annotation JSON or sample submission file in the archive.

The COCO-style training JSON contains 1,154 image records referencing 707 unique filenames, 8,199 annotation records, and four categories. The top-level keys are `annotations`, `categories`, `images`, `info`, and `licenses`. All referenced training filenames exist. The difference between image records and files reflects repeated filename references: 411 filenames have one image record, 145 have two, and 151 have three. Do not interpret the 1,154 records as 1,154 distinct image files.

`dataset_inventory.json` contains machine-readable counts and sizes. `dataset_manifest.json` lists every file with its exact byte size and SHA-256 hash, plus dimensions and modes for images. `dataset_tree.txt` lists every file path.

The entire `data/raw/` directory is ignored by Git. Inspection only; no preprocessing, clustering, training, or competition submissions were performed.
