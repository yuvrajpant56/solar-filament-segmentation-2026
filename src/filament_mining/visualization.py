"""Figures for one COCO image record at a time, with provenance in titles."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from .annotations import AnnotationIndex


def plot_record(image: np.ndarray, index: AnnotationIndex, image_id):
    """Show original, decoded outlines, colored instances and intensity histogram."""
    record = index.images[image_id]
    if image.shape != (record["height"], record["width"]):
        raise ValueError("Image shape does not match annotation record")
    annotations = index.by_image[image_id]
    fig, axes = plt.subplots(2, 2, figsize=(12, 11), constrained_layout=True)
    axes[0,0].imshow(image, cmap="gray", vmin=0, vmax=255)
    axes[0,0].set_title("Original grayscale JPEG")
    axes[0,1].imshow(image, cmap="gray", vmin=0, vmax=255)
    axes[0,1].set_title("Ground-truth outlines (one COCO record)")
    rgba = np.zeros((*image.shape, 4), dtype=np.float32)
    for i, annotation in enumerate(annotations):
        mask = index.decode(annotation)
        color = plt.get_cmap("turbo")((i+0.5)/max(1,len(annotations)))
        if mask.any():
            axes[0,1].contour(mask, levels=[0.5], colors=[color], linewidths=0.65)
            rgba[mask.astype(bool)] = color
            x, y, _, _ = annotation["bbox"]
            axes[1,0].text(x,y,str(i+1),color="white",fontsize=6)
    axes[1,0].set_facecolor("black")
    axes[1,0].imshow(rgba, interpolation="nearest")
    axes[1,0].set_title("Instance masks (numbers map to provenance JSON)")
    for ax in (axes[0,0],axes[0,1],axes[1,0]):
        ax.set_xlim(0,image.shape[1]); ax.set_ylim(image.shape[0],0)
        ax.set_xlabel("x (pixel column)"); ax.set_ylabel("y (pixel row)")
    axes[1,1].hist(image.ravel(), bins=256, range=(0,256), color="dimgray")
    axes[1,1].set(title="Original pixel intensities", xlabel="Intensity (uint8)", ylabel="Pixel count")
    fig.suptitle(f"{record['file_name']}\nCOCO image_id: {image_id} | {len(annotations)} instances", fontsize=11)
    return fig


def plot_areas(areas):
    """Histogram of stored annotation areas; each annotation is one observation."""
    fig, axes = plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    axes[0].hist(areas,bins=40)
    axes[0].set(xlabel="Stored area (pixels²)",ylabel="Annotation instances",title="All training annotation areas")
    axes[1].hist(np.log10(np.asarray(areas)+1),bins=40)
    axes[1].set(xlabel="log10(area + 1)",ylabel="Annotation instances",title="Area distribution on log scale")
    return fig


def plot_annotation_overlay(image: np.ndarray, index: AnnotationIndex, image_id):
    """Overlay cyan instance outlines directly on one unprocessed training image."""
    record = index.images[image_id]
    if image.shape != (record['height'], record['width']):
        raise ValueError('Image shape does not match annotation record')
    annotations = index.by_image[image_id]
    fig, ax = plt.subplots(figsize=(10,10), constrained_layout=True)
    ax.imshow(image, cmap='gray', vmin=0, vmax=255)
    for number, annotation in enumerate(annotations, 1):
        mask = index.decode(annotation)
        if mask.any():
            ax.contour(mask, levels=[0.5], colors=['cyan'], linewidths=1.1)
            x, y, _, _ = annotation['bbox']
            ax.text(x, y-8, str(number), color='yellow', fontsize=9,
                    bbox=dict(facecolor='black', alpha=0.5, edgecolor='none', pad=1))
    ax.set_title(f"{record['file_name']}\nCOCO record: {image_id}\n"
                 f"{len(annotations)} annotated filaments — cyan outlines, yellow instance numbers")
    ax.set_axis_off()
    return fig


def plot_preprocessing(variants, disk, foreground, title):
    """Compare aligned variants with outlines from exactly one COCO record."""
    fig, axes = plt.subplots(3, 3, figsize=(15, 14), constrained_layout=True)
    for ax, (name, image) in zip(axes.flat, variants.items()):
        ax.imshow(image, cmap='gray', vmin=0, vmax=255)
        if foreground.any() and not foreground.all():
            ax.contour(foreground, levels=[0.5], colors=['cyan'], linewidths=0.5)
        ax.set_title(name.replace('_', ' '))
        ax.axis('off')
    axes.flat[7].imshow(disk, cmap='gray', vmin=0, vmax=1)
    if foreground.any() and not foreground.all():
        axes.flat[7].contour(foreground, levels=[0.5], colors=['cyan'], linewidths=0.5)
    axes.flat[7].set_title('Estimated disk + annotation outlines')
    axes.flat[7].axis('off')
    ax = axes.flat[8]
    for name, image in variants.items():
        counts = np.bincount(image[disk], minlength=256)
        ax.plot(np.arange(256), counts / counts.sum(), label=name, linewidth=0.9)
    ax.set(xlabel='Intensity / feature response', ylabel='Fraction of disk pixels', yscale='log')
    ax.legend(fontsize=6)
    fig.suptitle(title, fontsize=10)
    return fig
