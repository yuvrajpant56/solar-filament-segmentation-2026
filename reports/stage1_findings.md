# Stage 1 findings

## Verified scope

All annotation metadata and all 887 physical JPEG files were inspected. Images were read sequentially, not retained as one in-memory dataset. The small run checked five images per split; the full run checked 707 training and 180 test images. Each inspection decoded 17 masks from three deterministic COCO records. The figures additionally visualize three physical training JPEGs (31 instances total); masks remain separate by COCO image record. No test annotations were used.

## Results

| Quantity | Result |
|---|---:|
| Physical training JPEGs | 707 |
| Physical test JPEGs | 180 |
| COCO image records | 1,154 |
| Annotation instances | 8,199 |
| Dimensions / dtype | 2048 × 2048 / uint8 |
| Global observed intensity extrema | 0–255 |
| Repeated training filenames | 296 |
| Missing filenames / corrupt images / broken references | 0 / 0 / 0 |
| Duplicate image-record IDs / annotation IDs | 0 / 0 |
| Sampled mask area mismatches | 0 of 17 |

| Category ID | Category name | Instances |
|---|---|---:|
| 1 | Left | 2,535 |
| 2 | Right | 2,590 |
| 3 | Unidentifiable | 3,074 |
| 4 | Ambiguous | 0 |

Image-record annotation counts: min 1, median 7, max 26. Physical-image counts across all constituent records: min 1, median 9, max 58. Both CSV count columns sum to 8,199, but they group those annotations differently; physical-image totals must not be treated as one annotator's target.

Stored annotation areas (pixels²): min 9; first quartile 670; median 1,228; third quartile 2,438; max 37,739; mean 2,119.8349798755944. Areas are strongly right-skewed. The repeated records mean these statistics are annotation-instance statistics, not statistics of independent physical filaments.

## Outputs

`stage1_sample/` and `stage1_full/` contain summary JSON and five CSV tables each. `figures/` contains three image panels, the area distribution, and provenance JSON. `test_results.txt` captures the unit-test results. `project_tree.txt` records the project layout, with large raw image collections and generated environment internals summarized.
