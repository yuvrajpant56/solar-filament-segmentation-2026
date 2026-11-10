"""CPU preprocessing without resizing. Images are 2-D uint8; masks are bool."""
import cv2
import numpy as np


def validate_image(image: np.ndarray) -> None:
    """Reject empty, color, or non-uint8 inputs rather than converting silently."""
    if not isinstance(image, np.ndarray) or image.ndim != 2 or not image.size or image.dtype != np.uint8:
        raise ValueError('Expected a nonempty 2-D uint8 image')


def normalize(image: np.ndarray) -> np.ndarray:
    """Map full-frame minimum/maximum to 0/255; constant images become zero."""
    validate_image(image)
    low, high = int(image.min()), int(image.max())
    if low == high:
        return np.zeros_like(image)
    return np.rint((image.astype(np.float32) - low) * (255 / (high - low))).astype(np.uint8)


def estimate_disk(image: np.ndarray, threshold: int = 20) -> np.ndarray:
    """Fill the largest external contour above a fixed brightness threshold.

    This is a heuristic, not a fitted solar limb. Filling the contour keeps dark
    filaments inside the disk. Constant images/no foreground fail explicitly.
    """
    validate_image(image)
    if not isinstance(threshold, int) or not 0 <= threshold < 255:
        raise ValueError('Disk threshold must be an integer in [0, 254]')
    if image.min() == image.max():
        raise ValueError('Cannot estimate disk from a constant image')
    binary = (image > threshold).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError('No disk foreground above threshold')
    mask = np.zeros_like(image)
    cv2.drawContours(mask, [max(contours, key=cv2.contourArea)], -1, 1, cv2.FILLED)
    return mask.astype(bool)


def clahe(image: np.ndarray, clip_limit: float = 2.0, grid_size: int = 8) -> np.ndarray:
    """Local contrast enhancement; grid_size is the tile count along each axis."""
    validate_image(image)
    if not np.isfinite(clip_limit) or clip_limit <= 0:
        raise ValueError('CLAHE clip limit must be positive and finite')
    if not isinstance(grid_size, int) or not 1 <= grid_size <= min(image.shape):
        raise ValueError('CLAHE grid size must fit the image')
    return cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(grid_size, grid_size)).apply(image)


def preprocess(image: np.ndarray, *, sigma: float = 1.0, kernel_size: int = 31,
               clip_limit: float = 2.0, grid_size: int = 8) -> dict[str, np.ndarray]:
    """Return independent variants and Gaussian -> CLAHE -> black-hat.

    Black-hat is a feature response: dark structures become bright. It is not
    directly comparable to original brightness. No variant applies a disk mask.
    """
    validate_image(image)
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError('Gaussian sigma must be positive and finite')
    if not isinstance(kernel_size, int) or kernel_size < 3 or kernel_size % 2 == 0 or kernel_size > min(image.shape):
        raise ValueError('Black-hat kernel must be odd, >=3, and fit the image')
    normalized = normalize(image)
    enhanced = clahe(image, clip_limit, grid_size)
    smooth = cv2.GaussianBlur(image, (0, 0), sigmaX=sigma)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    return {'original': image.copy(), 'normalized': normalized,
            'gaussian': smooth, 'clahe': enhanced,
            'normalized_clahe': clahe(normalized, clip_limit, grid_size),
            'black_hat': cv2.morphologyEx(image, cv2.MORPH_BLACKHAT, kernel),
            'gaussian_clahe_black_hat': cv2.morphologyEx(clahe(smooth, clip_limit, grid_size), cv2.MORPH_BLACKHAT, kernel)}


def intensity_statistics(image: np.ndarray, mask: np.ndarray) -> dict:
    """Statistics within a nonempty boolean region on the common 0--255 scale."""
    validate_image(image)
    if mask.shape != image.shape or mask.dtype != bool or not mask.any():
        raise ValueError('Expected a nonempty aligned boolean mask')
    values = image[mask]
    result = {'mean': float(values.mean()), 'std': float(values.std())}
    result.update({f'p{p}': float(np.percentile(values, p)) for p in (1, 5, 50, 95, 99)})
    return result
