"""Deterministic CPU K-means baseline and native-resolution evaluation."""
import cv2
import numpy as np
from .preprocessing import validate_image


def refined_disk(image):
    """Fill largest Otsu contour; retain interior dark filaments, exclude halo.

    This brightness-based estimate still needs limb review; annotations are not
    used to construct or adjust the mask.
    """
    validate_image(image)
    if image.min() == image.max():
        raise ValueError('Constant image has no identifiable disk')
    threshold, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(image)
    cv2.drawContours(mask, [max(contours, key=cv2.contourArea)], -1, 1, cv2.FILLED)
    return mask.astype(bool), float(threshold)


def segment(image, disk, *, seed=2026, clusters=3, fit_pixels=20000, bright=False):
    """Fit intensity-only K-means on sampled disk pixels, predict in chunks.

    Select darkest cluster for intensity images, brightest for black-hat.
    Ground truth never selects clusters. No spatial feature weighting yet.
    """
    validate_image(image)
    if disk.shape != image.shape or disk.dtype != bool or not disk.any():
        raise ValueError('Expected aligned nonempty boolean disk')
    if clusters < 2 or fit_pixels < clusters:
        raise ValueError('Need >=2 clusters and enough fitting pixels')
    positions = np.flatnonzero(disk)
    values = image.ravel()[positions]
    if np.unique(values).size < clusters:
        raise ValueError('Too few unique intensities for requested clusters')
    rng = np.random.default_rng(seed)
    sample = values[rng.choice(len(values), min(fit_pixels, len(values)), replace=False)].astype(np.float32)[:, None]
    cv2.setRNGSeed(seed)
    _, _, centers = cv2.kmeans(sample, clusters, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, .01), 5, cv2.KMEANS_PP_CENTERS)
    centers = centers.ravel()
    target = int(np.argmax(centers) if bright else np.argmin(centers))
    result = np.zeros(image.size, bool)
    for start in range(0, len(positions), 100000):
        ids = positions[start:start+100000]
        labels = np.abs(image.ravel()[ids, None].astype(float) - centers).argmin(axis=1)
        result[ids] = labels == target
    return result.reshape(image.shape), centers.tolist()


def metrics(prediction, truth):
    """Full-frame binary scores; excluded foreground counts as false negatives.

    Empty/empty IoU and Dice are 1; undefined precision/recall are 0.
    """
    if prediction.shape != truth.shape or prediction.dtype != bool or truth.dtype != bool:
        raise ValueError('Expected same-shape boolean masks')
    tp = int((prediction & truth).sum())
    fp = int((prediction & ~truth).sum())
    fn = int((~prediction & truth).sum())
    return dict(tp=tp, fp=fp, fn=fn, iou=tp/(tp+fp+fn) if tp+fp+fn else 1.,
                dice=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 1.,
                precision=tp/(tp+fp) if tp+fp else 0., recall=tp/(tp+fn) if tp+fn else 0.)


def segment_sampled(image, disk, *, method, seed=2026, clusters=3,
                    fit_pixels=2000, bright=False, eps=0.02, min_samples=20):
    """Intensity-only sampled clustering with explicit out-of-sample assignment.

    Ward hierarchy: assign remaining pixels to nearest sampled cluster mean.
    DBSCAN: assign to nearest sampled core point within eps; otherwise noise.
    Intensities are divided by 255. A 256-entry lookup keeps prediction cheap.
    These extensions are not full-pixel hierarchical clustering or DBSCAN.
    """
    from sklearn.cluster import AgglomerativeClustering, DBSCAN
    validate_image(image)
    if disk.dtype != bool or disk.shape != image.shape or not disk.any():
        raise ValueError('Expected aligned nonempty boolean disk')
    if method not in ('hierarchical', 'dbscan') or clusters < 2 or fit_pixels < clusters:
        raise ValueError('Invalid method, cluster count, or sample size')
    if not np.isfinite(eps) or eps <= 0 or min_samples < 1:
        raise ValueError('Invalid DBSCAN parameters')
    values = image[disk]
    rng = np.random.default_rng(seed)
    sample = values[rng.choice(len(values), min(fit_pixels,len(values)),replace=False)].astype(float)[:,None]/255
    if len(sample) < clusters:
        raise ValueError('Too few sampled pixels')
    levels = np.arange(256)[:,None]/255
    if method == 'hierarchical':
        labels = AgglomerativeClustering(n_clusters=clusters, linkage='ward').fit_predict(sample)
        centers = np.array([sample[labels==k].mean() for k in range(clusters)])
        lookup = np.abs(levels-centers).argmin(axis=1)
        ids = np.arange(clusters)
    else:
        model = DBSCAN(eps=eps,min_samples=min_samples,n_jobs=1).fit(sample)
        labels = model.labels_
        ids = np.unique(labels[labels>=0])
        centers = np.array([sample[labels==k].mean() for k in ids])
        lookup = np.full(256,-1)
        if len(model.core_sample_indices_):
            core = sample[model.core_sample_indices_,0]
            distances = np.abs(levels-core)
            nearest = distances.argmin(axis=1)
            valid = distances[np.arange(256),nearest] <= eps
            lookup[valid] = labels[model.core_sample_indices_[nearest[valid]]]
    metadata = dict(centers=(centers*255).tolist(), clusters_found=len(ids),
                    sampled_pixels=len(sample), noise_fraction=float(np.mean(lookup[values]<0)))
    if not len(ids):
        return np.zeros_like(disk), metadata
    target = ids[np.argmax(centers) if bright else np.argmin(centers)]
    return disk & (lookup[image]==target), metadata
