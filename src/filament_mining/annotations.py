"""COCO records retain original IDs, metadata, and separate annotator groups."""
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from pycocotools import mask as coco_mask


class AnnotationIndex:
    """Validate IDs/references and index records without combining annotations."""

    def __init__(self, data: dict):
        self.data = data
        self.images = self._unique(data, "images")
        self.annotations = self._unique(data, "annotations")
        self.categories = self._unique(data, "categories")
        self.by_image = {key: [] for key in self.images}
        self.by_filename = defaultdict(list)
        self.issues = []
        for key, record in self.images.items():
            if not isinstance(record.get("file_name"), str):
                raise ValueError(f"Invalid filename: {key}")
            for dim in ("height", "width"):
                if not isinstance(record.get(dim), int) or record[dim] <= 0:
                    raise ValueError(f"Invalid {dim}: {key}")
            self.by_filename[record["file_name"]].append(key)
        for category in self.categories.values():
            if not isinstance(category.get("name"), str):
                raise ValueError("Category needs a name")
        for key, annotation in self.annotations.items():
            if annotation.get("image_id") not in self.images:
                self.issues.append(f"Annotation {key}: missing image_id {annotation.get('image_id')}")
            else:
                self.by_image[annotation["image_id"]].append(annotation)
            if annotation.get("category_id") not in self.categories:
                self.issues.append(f"Annotation {key}: unknown category_id")
            area = annotation.get("area")
            if not isinstance(area, (int, float)) or not np.isfinite(area) or area < 0:
                self.issues.append(f"Annotation {key}: invalid area")
            if not isinstance(annotation.get("segmentation"), (list, dict)):
                self.issues.append(f"Annotation {key}: missing/invalid segmentation")

    @staticmethod
    def _unique(data: dict, key: str) -> dict:
        if not isinstance(data.get(key), list):
            raise ValueError(f"Expected COCO list: {key}")
        result = {}
        for record in data[key]:
            if not isinstance(record, dict) or not isinstance(record.get("id"), (str, int)):
                raise ValueError(f"Invalid {key} record/id")
            if record["id"] in result:
                raise ValueError(f"Duplicate {key} ID: {record['id']}")
            result[record["id"]] = record
        return result

    @classmethod
    def read(cls, path: Path) -> "AnnotationIndex":
        with Path(path).open() as stream:
            data = json.load(stream)
        if not isinstance(data, dict):
            raise ValueError("COCO JSON must be an object")
        return cls(data)

    def decode(self, annotation: dict) -> np.ndarray:
        """Rasterize polygon x/y coordinates to a uint8 mask indexed [y, x].

        Supports standard COCO polygon, compressed RLE, and uncompressed RLE.
        Only polygons are present in the downloaded MAGFiLO training JSON.
        """
        record = self.images[annotation["image_id"]]
        return decode_segmentation(annotation["segmentation"], record["height"], record["width"])


def decode_segmentation(segmentation, height: int, width: int) -> np.ndarray:
    """Decode COCO segmentation at native resolution with explicit validation."""
    if isinstance(segmentation, list):
        if not segmentation:
            raise ValueError("Empty polygon segmentation")
        for polygon in segmentation:
            coords = np.asarray(polygon, dtype=float)
            if coords.ndim != 1 or len(coords) < 6 or len(coords) % 2 or not np.isfinite(coords).all():
                raise ValueError("Invalid polygon coordinates")
            if (coords[::2] < 0).any() or (coords[::2] > width).any() or (coords[1::2] < 0).any() or (coords[1::2] > height).any():
                raise ValueError("Polygon outside image bounds")
        rle = coco_mask.merge(coco_mask.frPyObjects(segmentation, height, width))
    elif isinstance(segmentation, dict):
        if segmentation.get("size") != [height, width]:
            raise ValueError("RLE size does not match image record")
        counts = segmentation.get("counts")
        if isinstance(counts, list):
            if any(not isinstance(n, int) or n < 0 for n in counts) or sum(counts) != height * width:
                raise ValueError("Invalid RLE counts")
            rle = coco_mask.frPyObjects(segmentation, height, width)
        elif isinstance(counts, (str, bytes)):
            rle = dict(segmentation)
            if isinstance(counts, str):
                rle["counts"] = counts.encode("ascii")
        else:
            raise ValueError("Unsupported RLE counts")
    else:
        raise ValueError("Unsupported segmentation encoding")
    mask = coco_mask.decode(rle)
    if mask.shape != (height, width) or not np.isin(mask, [0, 1]).all():
        raise ValueError("Decoded mask shape/values invalid")
    return mask.astype(np.uint8, copy=False)
