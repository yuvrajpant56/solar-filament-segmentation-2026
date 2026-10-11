# Stage 1 review follow-up

## Category semantics verified against primary documentation

The [MAGFiLO paper, Labels section](https://www.nature.com/articles/s41597-024-03876-y) identifies Left and Right as chirality labels based on barb orientation. Unidentifiable means that chirality cannot be discerned because barbs are invisible. Ambiguous was used for contradictory barb orientations; reviewers subsequently reassigned those cases, leaving none in the released dataset. Thus the zero count is expected, not evidence of an import error.

Project implication: intensity clusters must not be equated with chirality categories or assigned four clusters merely because four category IDs exist.

## Repeated records

The [dataset authors' documentation](https://www.mlecofi.net/magfilo) describes independent annotators and explains why labels were not aggregated: annotators can disagree on both filament boundaries and whether a structure is one filament or several.

The competition training JSON contains 296 filenames with multiple records. Of those, 256 have unequal annotation counts across records. For example, `20110114105034Ch.jpeg` has five annotations in record `010101-20110114105034Ch` and ten in `010103-20110114105034Ch`. The audit is saved in `repeated_record_review.json`.

These are count comparisons, not measurements of instance-level agreement. Equal counts do not imply identical masks or labels. Keep the original image IDs, annotation IDs, and physical filenames. Future train/validation partitions should at least group by physical filename; nearby observations may need additional temporal grouping. Do not count annotations across records as independent physical filaments or automatically deduplicate/merge them.

## Git readiness

The repository already contained commit `4f74ec9` (`feat: implement MAGFiLO dataset inspection and annotation utilities`) when this review began. It was preserved. No tracked raw data, virtual environment, `.env`, or `.kaggle` files were found. No commit or push was performed during this follow-up.

## Reproduce the review

From the project root with the editable package installed:

```sh
.venv/bin/python scripts/review_repeated_records.py --output reports
.venv/bin/python scripts/inspect_dataset.py --output reports/stage1_masks_full --sample-size 5 --check-masks --mask-records 0
```

The second command covers all COCO records and masks; its JPEG intensity checks are a five-per-split sample. The prior `stage1_full` report remains the exhaustive JPEG check.

## Completed full-mask validation

All 8,199 masks from all 1,154 COCO image records decoded successfully at native resolution. Shape and binary-value validation passed. Every decoded area exactly matched its stored annotation area: zero discrepancies, zero reported issues. The per-annotation CSV was independently checked for 8,199 populated decoded areas and no mask errors. See `stage1_masks_full/summary.json` and `stage1_masks_full/annotations.csv`.

This verifies encoding consistency; it does not prove scientific correctness of the human boundaries or agreement between annotators. Raw files were read only.
