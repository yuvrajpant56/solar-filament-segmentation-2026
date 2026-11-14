# Stage 3: sampled intensity-clustering comparison

Five development and five held-out physical training images; no parameter tuning on holdout. All methods fit 2,000 pixels per image. This is a small demonstration, not evaluation of all 707 images.

| Split | Method | Variant | IoU | Dice | Precision | Recall |
|---|---|---|---:|---:|---:|---:|
| development | kmeans | black_hat | 0.0338 | 0.0638 | 0.0500 | 0.4435 |
| development | kmeans | clahe | 0.0150 | 0.0295 | 0.0152 | 0.6478 |
| development | kmeans | gaussian | 0.0060 | 0.0118 | 0.0062 | 0.1606 |
| development | kmeans | gaussian_clahe_black_hat | 0.0265 | 0.0513 | 0.0269 | 0.7037 |
| development | kmeans | original | 0.0062 | 0.0122 | 0.0064 | 0.1607 |
| development | hierarchical | black_hat | 0.0334 | 0.0629 | 0.0491 | 0.4410 |
| development | hierarchical | clahe | 0.0174 | 0.0338 | 0.0176 | 0.6620 |
| development | hierarchical | gaussian | 0.0050 | 0.0100 | 0.0052 | 0.1677 |
| development | hierarchical | gaussian_clahe_black_hat | 0.0260 | 0.0502 | 0.0264 | 0.7150 |
| development | hierarchical | original | 0.0045 | 0.0089 | 0.0048 | 0.1292 |
| development | dbscan | black_hat | 0.0056 | 0.0112 | 0.0056 | 0.9011 |
| development | dbscan | clahe | 0.0056 | 0.0112 | 0.0056 | 0.8706 |
| development | dbscan | gaussian | 0.0063 | 0.0125 | 0.0063 | 0.9985 |
| development | dbscan | gaussian_clahe_black_hat | 0.0048 | 0.0096 | 0.0048 | 0.7667 |
| development | dbscan | original | 0.0063 | 0.0126 | 0.0063 | 0.9985 |
| holdout | kmeans | black_hat | 0.0074 | 0.0145 | 0.0156 | 0.1492 |
| holdout | kmeans | clahe | 0.0155 | 0.0301 | 0.0158 | 0.5676 |
| holdout | kmeans | gaussian | 0.0081 | 0.0158 | 0.0088 | 0.0898 |
| holdout | kmeans | gaussian_clahe_black_hat | 0.0230 | 0.0444 | 0.0235 | 0.7463 |
| holdout | kmeans | original | 0.0088 | 0.0172 | 0.0095 | 0.1257 |
| holdout | hierarchical | black_hat | 0.0119 | 0.0228 | 0.0126 | 0.2523 |
| holdout | hierarchical | clahe | 0.0140 | 0.0273 | 0.0142 | 0.5967 |
| holdout | hierarchical | gaussian | 0.0099 | 0.0191 | 0.0103 | 0.1545 |
| holdout | hierarchical | gaussian_clahe_black_hat | 0.0232 | 0.0451 | 0.0237 | 0.7336 |
| holdout | hierarchical | original | 0.0085 | 0.0166 | 0.0092 | 0.1505 |
| holdout | dbscan | black_hat | 0.0054 | 0.0107 | 0.0054 | 0.9466 |
| holdout | dbscan | clahe | 0.0054 | 0.0106 | 0.0054 | 0.9643 |
| holdout | dbscan | gaussian | 0.0057 | 0.0112 | 0.0057 | 0.9983 |
| holdout | dbscan | gaussian_clahe_black_hat | 0.0048 | 0.0095 | 0.0048 | 0.7984 |
| holdout | dbscan | original | 0.0057 | 0.0113 | 0.0057 | 0.9983 |

## Interpretation and limits

These intensity-only baselines can label large non-filament regions. Compare the masks, not just aggregate scores. Ward uses nearest-mean assignment outside its sample; DBSCAN uses nearest-core assignment within epsilon and treats noise as background. Neither is a full-pixel fit. The solar disk remains a brightness-based estimate, not a validated limb model. Repeated records are scored separately and averaged within each physical image. No claim of segmentation improvement or broad generalization follows from this small run.

## Checks

development/DBSCAN: 53/55 record/variant evaluations have fewer than two fitted clusters; these are not useful foreground/background separations.
holdout/DBSCAN: 40/40 record/variant evaluations have fewer than two fitted clusters; these are not useful foreground/background separations.
