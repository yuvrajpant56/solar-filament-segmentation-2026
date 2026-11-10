# Stage 2 findings



Processed 5 of 5 selected training images.

Each figure uses one annotation record. Coverage checks keep all records separate.

Normalization stretches the full-frame range; it changes nothing when that range is already 0–255.

Gaussian smoothing reduces local variation. CLAHE changes local contrast.

Black-hat is a bright response to dark structures, not an enhanced original intensity image.

The disk mask is a threshold-and-contour estimate. It is not applied to the processed images.

Histograms use estimated disk pixels; CSV statistics include both disk and full frame.

These comparisons do not establish improved segmentation performance.



## Checks

No disk coverage or heuristic quality warnings in the sampled records.

## Visual review

The first sample has an irregular estimated disk boundary that includes some faint outer background. All annotated foreground is retained across the nine sampled records, but this does not establish accurate limb extraction. Refine or review the disk estimate before using it to restrict clustering. Disk fractions range from 73.36% to 79.93% across the five images.
