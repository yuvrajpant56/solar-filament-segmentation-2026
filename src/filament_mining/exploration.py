"""Auditable, streaming dataset summaries and per-record CSV tables."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import random
import numpy as np
from .annotations import AnnotationIndex
from .dataset import DEFAULT_ROOT, index_images, load_image


def common_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--annotations", type=Path, help="Defaults to training JSON under dataset root")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    return parser


def inputs(args):
    path = args.annotations or args.dataset_root / "train/MAGFiLO_1.0_Annotations_kaggle2026_train.json"
    return AnnotationIndex.read(path), index_images(args.dataset_root / "train/train_images")


def safe_output(output: Path, dataset_root: Path):
    """Refuse report output inside the original dataset or its raw parent."""
    raw = next((p for p in [dataset_root, *dataset_root.parents] if p.name == "raw"), dataset_root)
    if output.resolve().is_relative_to(raw.resolve()):
        raise ValueError("Output must be outside original dataset")
    output.mkdir(parents=True, exist_ok=True)


def sample_keys(keys, count: int, seed: int):
    keys = sorted(keys)
    if count < 0:
        raise ValueError("Sample size cannot be negative")
    return keys if count == 0 else sorted(random.Random(seed).sample(keys, min(count, len(keys))))


def write_csv(path: Path, rows: list[dict], fields: list[str]):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def inspect(args) -> dict:
    safe_output(args.output, args.dataset_root)
    index, train = inputs(args)
    test = index_images(args.dataset_root / "test/test_images")
    issues = list(index.issues)
    missing = sorted(set(index.by_filename) - set(train))
    issues.extend(f"Missing training JPEG: {name}" for name in missing)
    record_rows = []
    for key, record in index.images.items():
        record_rows.append({"image_id": key, "file_name": record["file_name"], "width": record["width"], "height": record["height"], "annotation_count": len(index.by_image[key])})
    physical_rows = [{"file_name": name, "record_count": len(index.by_filename.get(name, [])), "image_ids": json.dumps(index.by_filename.get(name, [])), "annotation_count_across_records": sum(len(index.by_image[k]) for k in index.by_filename.get(name, []))} for name in sorted(set(train) | set(index.by_filename))]
    image_rows = []
    for split, files in (("train", train), ("test", test)):
        for name in sample_keys(files, args.sample_size, args.seed):
            row = {"split": split, "file_name": name, "width": "", "height": "", "dtype": "", "minimum": "", "maximum": "", "error": ""}
            try:
                image = load_image(files[name])
                row.update(width=image.shape[1], height=image.shape[0], dtype=str(image.dtype), minimum=int(image.min()), maximum=int(image.max()))
                if split == "train":
                    for key in index.by_filename.get(name, []):
                        r = index.images[key]
                        if image.shape != (r["height"], r["width"]):
                            issues.append(f"Image/record dimension mismatch: {key}")
            except (OSError, ValueError) as exc:
                row["error"] = str(exc)
                issues.append(f"Unreadable/invalid image {split}/{name}: {exc}")
            image_rows.append(row)
    annotation_rows = []
    checked = 0
    selected = set(sample_keys(index.images, args.mask_records, args.seed)) if args.check_masks else set()
    for key, ann in index.annotations.items():
        row = {"annotation_id": key, "image_id": ann.get("image_id"), "category_id": ann.get("category_id"), "area": ann.get("area"), "decoded_area": "", "area_difference": "", "mask_error": ""}
        if ann.get("image_id") in selected:
            try:
                mask = index.decode(ann)
                row["decoded_area"] = int(mask.sum())
                row["area_difference"] = row["decoded_area"] - ann["area"]
                checked += 1
            except (ValueError, KeyError, TypeError, OverflowError) as exc:
                row["mask_error"] = str(exc)
                issues.append(f"Mask {key}: {exc}")
        annotation_rows.append(row)
    areas = np.array([a["area"] for a in index.annotations.values() if isinstance(a.get("area"), (int, float)) and np.isfinite(a["area"]) and a["area"] >= 0])
    bins, edges = np.histogram(areas, bins=30)
    valid = [r for r in image_rows if not r["error"]]
    summary = {
        "scope": {"image_sample_size_per_split": args.sample_size, "seed": args.seed, "mask_checks_enabled": args.check_masks, "mask_record_sample_size": args.mask_records, "zero_sample_size_means_all": True},
        "physical_images": {"train": len(train), "test": len(test), "total": len(train)+len(test)},
        "coco_image_records": len(index.images), "annotation_instances": len(index.annotations),
        "categories": {str(k): r["name"] for k, r in index.categories.items()},
        "category_counts": {str(k): sum(a["category_id"] == k for a in index.annotations.values()) for k in index.categories},
        "segmentation_encodings": dict(Counter(type(a.get("segmentation")).__name__ for a in index.annotations.values())),
        "unique_referenced_filenames": len(index.by_filename),
        "repeated_filenames": sum(len(ids)>1 for ids in index.by_filename.values()),
        "records_per_filename_distribution": dict(Counter(len(ids) for ids in index.by_filename.values())),
        "missing_filenames": missing, "unreferenced_training_files": sorted(set(train)-set(index.by_filename)),
        "duplicate_record_ids": 0, "duplicate_annotation_ids": 0,
        "images_checked": len(image_rows), "invalid_images": sum(bool(r["error"]) for r in image_rows),
        "observed_dimensions_dtype": dict(Counter(f"{r['width']}x{r['height']} {r['dtype']}" for r in valid)),
        "observed_intensity_range": [min(r["minimum"] for r in valid), max(r["maximum"] for r in valid)] if valid else None,
        "masks_decoded": checked,
        "nonzero_area_differences": sum(r["area_difference"] != "" and r["area_difference"] != 0 for r in annotation_rows),
        "annotation_area": {"count": len(areas), "min": float(areas.min()), "max": float(areas.max()), "mean": float(areas.mean()), "percentiles_0_25_50_75_100": np.percentile(areas, [0,25,50,75,100]).tolist()} if len(areas) else {},
        "issues": issues,
        "notes": ["Physical-image annotation counts sum separate records for auditing, not merged masks.", "Duplicate IDs are rejected before inspection; repeated filenames are preserved.", "Annotation area statistics use stored pixel areas; decoded area differences are reported separately.", "No test annotations are used."]
    }
    write_csv(args.output / "image_records.csv", record_rows, list(record_rows[0]) if record_rows else ["image_id"])
    write_csv(args.output / "physical_images.csv", physical_rows, list(physical_rows[0]) if physical_rows else ["file_name"])
    write_csv(args.output / "image_checks.csv", image_rows, list(image_rows[0]) if image_rows else ["file_name"])
    write_csv(args.output / "annotations.csv", annotation_rows, list(annotation_rows[0]) if annotation_rows else ["annotation_id"])
    write_csv(args.output / "area_histogram.csv", [{"lower": float(edges[i]), "upper": float(edges[i+1]), "count": int(n)} for i,n in enumerate(bins)], ["lower","upper","count"])
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    return summary
