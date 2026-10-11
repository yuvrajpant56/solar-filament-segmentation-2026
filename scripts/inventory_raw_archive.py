"""Inventory original files without changing images or annotations."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
REPORTS = ROOT / "reports"


def main():
    files = sorted(p for p in RAW.rglob("*") if p.is_file())
    if not files:
        raise SystemExit("No dataset files found in data/raw; download and extract first.")
    records, annotations, dimensions = [], [], Counter()
    for path in files:
        record = {"path": path.relative_to(RAW).as_posix(), "bytes": path.stat().st_size}
        digest = sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        record["sha256"] = digest.hexdigest()
        if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}:
            with Image.open(path) as image:
                image.load()
                record.update(width=image.width, height=image.height, mode=image.mode, format=image.format)
                dimensions[f"{image.width} x {image.height}, {image.mode}"] += 1
        elif path.suffix.lower() == ".json":
            data = json.loads(path.read_text())
            summary = {"path": record["path"], "bytes": record["bytes"], "top_level_type": type(data).__name__}
            if isinstance(data, dict):
                summary["keys"] = sorted(data)
                for key in ("images", "annotations", "categories", "licenses"):
                    if isinstance(data.get(key), list):
                        summary[f"{key}_count"] = len(data[key])
                if isinstance(data.get("images"), list):
                    summary["unique_image_filenames"] = len({item.get("file_name") for item in data["images"]})
                    summary["declared_dimensions"] = dict(Counter(f"{item.get('width')} x {item.get('height')}" for item in data["images"]))
            annotations.append(summary)
        records.append(record)
    directories = sorted({p.parent.relative_to(RAW).as_posix() for p in files})
    summary = {
        "source": "https://www.kaggle.com/competitions/filament-segmentation-2026/data",
        "file_count_including_archives": len(records),
        "total_bytes_including_archives": sum(r["bytes"] for r in records),
        "extracted_bytes": sum(r["bytes"] for r in records if not r["path"].endswith(".zip")),
        "image_count": sum(dimensions.values()),
        "image_dimensions_and_modes": dict(dimensions),
        "annotations": annotations,
        "directories": {
            directory: {
                "files": sum(Path(r["path"]).parent.as_posix() == directory for r in records),
                "images": sum(Path(r["path"]).parent.as_posix() == directory and "width" in r for r in records),
                "bytes": sum(r["bytes"] for r in records if Path(r["path"]).parent.as_posix() == directory),
            } for directory in directories
        },
    }
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "dataset_manifest.json").write_text(json.dumps(records, indent=2) + "\n")
    (REPORTS / "dataset_inventory.json").write_text(json.dumps(summary, indent=2) + "\n")
    (REPORTS / "dataset_tree.txt").write_text("data/raw/\n" + "\n".join(r["path"] for r in records) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
