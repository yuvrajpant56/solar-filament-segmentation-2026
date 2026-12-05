"""Plot all evaluated preprocessing comparisons from saved final summaries."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from plot_parameter_selection import ROOT, STYLE, save_figure

VARIANTS = ['original', 'gaussian', 'clahe', 'blackhat', 'gaussian_clahe', 'combined']
LABELS = ['Original', 'Gaussian', 'CLAHE', 'Black-hat', 'Gaussian +\nCLAHE', 'Gaussian + CLAHE\n+ Black-hat']
METHODS = [('kmeans', 'K-means'), ('hierarchical', 'Hierarchical'), ('dbscan', 'DBSCAN')]


def load_results():
    """Require exactly one evaluated result for each variant/method pair."""
    results = {}
    for study in ['course50_200', 'preprocessing_ablation', 'gaussian_clahe']:
        folder = ROOT / 'runs' / study / 'final'
        manifest = json.loads((folder / 'collection_manifest.json').read_text())
        if manifest['status'] != 'complete' or manifest['phase'] != 'evaluation':
            raise ValueError(f'Incomplete evaluation: {study}')
        for row in json.loads((folder / 'summary.json').read_text()):
            candidate = row['candidate']
            key = (candidate['preprocessing'].get('variant', 'combined'), candidate['method'])
            if key in results:
                raise ValueError(f'Duplicate result: {key}')
            for metric in ['iou', 'dice', 'precision', 'recall']:
                if not np.isfinite(row[metric]) or not 0 <= row[metric] <= 1:
                    raise ValueError(f'Invalid {metric}: {key}')
            results[key] = row
    if set(results) != {(v, m) for v in VARIANTS for m, _ in METHODS}:
        raise ValueError('Missing or unexpected results')
    return results


def plot_metric(results, metric):
    fig, ax = plt.subplots(figsize=(7.5, 4.4), layout='constrained')
    x = np.arange(len(VARIANTS)); width = .25
    for i, (method, label) in enumerate(METHODS):
        values = [results[(v, method)][metric] for v in VARIANTS]
        ax.bar(x + (i - 1) * width, values, width, label=label,
               color=['#0072B2', '#E69F00', '#009E73'][i],
               hatch=['', '//', '..'][i], edgecolor='black', linewidth=.4)
    ax.set(xticks=x, xticklabels=LABELS, ylabel=f'Mean evaluation {metric.upper() if metric == "iou" else metric.capitalize()}')
    maximum = max(results[(v, m)][metric] for v in VARIANTS for m, _ in METHODS)
    ax.set_ylim(0, min(1, maximum * 1.3))
    ax.set_axisbelow(True); ax.grid(axis='y', alpha=.2, linewidth=.6)
    ax.legend(frameon=False, ncol=3, loc='upper left')
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metric', choices=['all', 'iou', 'dice', 'precision', 'recall'], default='all')
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args(); results = load_results()
    with plt.rc_context(STYLE):
        for metric in ['iou', 'dice', 'precision', 'recall']:
            if args.metric not in ('all', metric):
                continue
            fig = plot_metric(results, metric)
            caption = (f'Evaluation {metric} for six preprocessing variants and three clustering algorithms. '
                       'Bars are means over the same 200 physical images and three seeds, with annotation records '
                       'averaged within each image first. Parameters were selected on 50 separate development images. '
                       'No uncertainty bars are shown. Vertical scales differ between metrics. '
                       'Additional preprocessing comparisons were exploratory after earlier evaluation inspection.')
            save_figure(fig, args.output, f'evaluation_{metric}', caption)
            print(f'Saved evaluation_{metric}: 600-dpi PNG, SVG and caption')
    for method, label in METHODS:
        row = results[('combined', method)]
        print(label, {k: round(row[k], 4) for k in ['iou', 'dice', 'precision', 'recall']})


if __name__ == '__main__':
    main()
