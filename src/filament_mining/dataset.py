"""Physical JPEG indexing and lazy, strict grayscale loading."""
from pathlib import Path
import numpy as np
from PIL import Image

DEFAULT_ROOT = Path("data/raw/MAGFiLO_1.0_Kaggle_2026")


def index_images(directory: Path) -> dict[str, Path]:
    """Index filenames; refuse ambiguous physical paths instead of overwriting."""
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    result = {}
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg"}:
            if path.name in result:
                raise ValueError(f"Duplicate physical filename: {path.name}")
            result[path.name] = path
    return result


def load_image(path: Path, expected_shape: tuple[int, int] = (2048, 2048)) -> np.ndarray:
    """Load one JPEG as uint8 (height, width), without implicit conversion."""
    with Image.open(path) as image:
        if image.format != "JPEG" or image.mode != "L":
            raise ValueError(f"Expected grayscale JPEG, got {image.format}/{image.mode}: {path}")
        array = np.array(image)
    if array.shape != expected_shape or array.dtype != np.uint8:
        raise ValueError(f"Invalid shape/dtype {array.shape}/{array.dtype}: {path}")
    return array
