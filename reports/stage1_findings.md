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

## Checks and limitations

- 18 unit tests passed, covering grayscale/dtype/dimension checks, missing/corrupt files, ambiguous physical paths, repeated COCO references, duplicate IDs, malformed metadata, polygon placement, multipolygon union, and compressed/uncompressed RLE decoding.
- Four `pycocotools` NumPy deprecation warnings remain visible in the test output. They did not affect the assertions. No warnings were suppressed.
- Plotting initially reported unwritable system font-cache paths in the sandbox, then built the Matplotlib cache and completed. All four generated figures were visually reviewed.
- Initial `pip freeze` could not resolve the editable package against Git because the repository has no commits. The saved dependency snapshot excludes that local editable-path entry; install the project itself with `pip install -e .`.
- No exhaustive rasterization of all 8,199 masks was performed. Full mask checking is available through `--mask-records 0`.
- SHA-256 verification of the original 889 raw files found zero mismatches.
- Original inventory reports and the original script were preserved. No preprocessing, clustering, training, submission, commit, or push was performed.

## Outputs

`stage1_sample/` and `stage1_full/` contain summary JSON and five CSV tables each. `figures/` contains three image panels, the area distribution, and provenance JSON. `test_results.txt` captures the unit-test results. `project_tree.txt` records the project layout, with large raw image collections and generated environment internals summarized.
