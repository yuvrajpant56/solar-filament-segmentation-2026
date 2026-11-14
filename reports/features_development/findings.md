# Spatial and texture feature experiment

## Scope

Tuned 14 predeclared configurations on five development images. Froze the highest image-averaged IoU configuration before evaluating five previously unused holdout images. The prior five holdout images were excluded. No competition test images were used.

## Observed errors

The intensity-only error plot primarily labels the dark solar rim, producing many false positives and missing interior filaments. Texture features detect more interior structures but still label non-filament texture. These figures show one COCO record at a time.

## Results

| Split | Configuration | IoU | Dice | Precision | Recall |
|---|---|---:|---:|---:|---:|
| Development | intensity_baseline | 0.0052 | 0.0104 | 0.0055 | 0.1357 |
| Development | response_baseline | 0.0397 | 0.0755 | 0.0413 | 0.6107 |
| Development | hierarchical_s0.15_k5 | 0.0593 | 0.1106 | 0.0695 | 0.3348 |
| Fresh holdout | intensity_baseline | 0.0063 | 0.0125 | 0.0065 | 0.1855 |
| Fresh holdout | response_baseline | 0.0192 | 0.0374 | 0.0195 | 0.6470 |
| Fresh holdout | hierarchical_s0.15_k5 | 0.0278 | 0.0536 | 0.0294 | 0.4004 |

Development: 0 annotation records have foreground excluded by the estimated disk. Those pixels remain false negatives in full-frame scoring.
Fresh holdout: 0 annotation records have foreground excluded by the estimated disk. Those pixels remain false negatives in full-frame scoring.

## Frozen configuration

{"name": "hierarchical_s0.15_k5", "method": "hierarchical", "weights": [0.25, 1, 1, 0.5, 0.15, 0.15], "clusters": 5, "target": "response"}

Analysis size: 512 × 512; 2,000 fitting pixels per image; seed 2026. Features: intensity, black-hat response, local darkness, local standard deviation, x, y. Texture windows are 9 × 9 on the analysis grid. Predictions are resized with nearest-neighbor interpolation; annotations remain at 2048 × 2048. Ward uses nearest-cluster-mean assignment for unsampled pixels. Target cluster is chosen by image-derived response, not annotation overlap.

## Limits and next execution

Only five new holdout images were evaluated; these results do not establish broad generalization. Resolution reduction can remove thin filaments, and the solar disk remains heuristic. Do not compare directly with old native-resolution Stage 3 scores as if only features changed. Use the matched baselines above. No parameter changes were made after holdout scoring. The remaining 131 holdout images are available for a larger frozen-setting HPC evaluation; that job has not been submitted. Keep prior manifests and use the provided command.

Visual review of the first fresh holdout prediction shows a persistent rim false-positive ring and missed small interior filaments. This confirms that higher mean IoU does not resolve the main failure modes.
