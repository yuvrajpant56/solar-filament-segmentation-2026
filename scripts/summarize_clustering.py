"""Summarize completed Stage 3 runs without changing their scores."""
import argparse
import csv
import json
from pathlib import Path

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--reports',type=Path,default=Path('reports/stage3'))
a=p.parse_args()
lines=['# Stage 3: sampled intensity-clustering comparison','','Five development and five held-out physical training images; no parameter tuning on holdout. All methods fit 2,000 pixels per image. This is a small demonstration, not evaluation of all 707 images.','','| Split | Method | Variant | IoU | Dice | Precision | Recall |','|---|---|---|---:|---:|---:|---:|']
issues=[]
for split in ['development','holdout']:
    for method in ['kmeans','hierarchical','dbscan']:
        root=a.reports/split/method
        summary=json.loads((root/'summary.json').read_text())
        for variant,stats in summary.items():
            lines.append(f'| {split} | {method} | {variant} | '+ ' | '.join(f'{stats[k]:.4f}' for k in ['iou','dice','precision','recall'])+' |')
        rows=list(csv.DictReader((root/'metrics.csv').open()))
        excluded={(r['file_name'],r['image_id'],r['excluded_foreground']) for r in rows if int(r['excluded_foreground'])}
        if excluded: issues.append(f'{split}/{method}: {len(excluded)} records have excluded foreground; full-frame scores include it as false negatives.')
        if method=='dbscan':
            degenerate=sum(json.loads(r['centers'])['clusters_found'] < 2 for r in rows)
            issues.append(f'{split}/DBSCAN: {degenerate}/{len(rows)} record/variant evaluations have fewer than two fitted clusters; these are not useful foreground/background separations.')
lines+=['','## Interpretation and limits','','These intensity-only baselines can label large non-filament regions. Compare the masks, not just aggregate scores. Ward uses nearest-mean assignment outside its sample; DBSCAN uses nearest-core assignment within epsilon and treats noise as background. Neither is a full-pixel fit. The solar disk remains a brightness-based estimate, not a validated limb model. Repeated records are scored separately and averaged within each physical image. No claim of segmentation improvement or broad generalization follows from this small run.','','## Checks','']+issues
(a.reports/'findings.md').write_text('\n'.join(lines)+'\n')
