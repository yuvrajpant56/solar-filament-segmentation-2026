"""Publication figures from saved full-pipeline development scores (no refitting)."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FIG_WIDTH = 7.5
DPI = 600
STYLE = {
    'font.family': 'DejaVu Sans', 'font.size': 10,
    'axes.labelsize': 11, 'xtick.labelsize': 9, 'ytick.labelsize': 9,
    'legend.fontsize': 9, 'axes.spines.top': False,
    'axes.spines.right': False, 'axes.linewidth': .8,
    'svg.fonttype': 'none', 'savefig.facecolor': 'white',
}
COLORS = ['#0072B2', '#D55E00']


def save_figure(fig, output, name, caption):
    """Export 600-dpi PNG plus editable vector SVG; keep captions external."""
    output.mkdir(parents=True, exist_ok=True)
    for extension in ('png', 'svg'):
        fig.savefig(output / f'{name}.{extension}', dpi=DPI)
    (output / f'{name}_caption.txt').write_text(caption + '\n')
    plt.close(fig)


def plot_cluster_count(rows, winner):
    """Compare cluster counts at each spatial weight with seed SD error bars."""
    fig, ax = plt.subplots(figsize=(FIG_WIDTH, 4.5), layout='constrained')
    weights = sorted({r['candidate']['spatial_weight'] for r in rows})
    for index, weight in enumerate(weights):
        points = sorted((r for r in rows if r['candidate']['spatial_weight'] == weight),
                        key=lambda r: r['candidate']['clusters'])
        ax.errorbar([r['candidate']['clusters'] for r in points],
                    [r['iou'] for r in points],
                    yerr=[r['iou_seed_std'] for r in points],
                    marker=['o', 's'][index], linestyle=['-', '--'][index],
                    color=COLORS[index], linewidth=1.5, markersize=5, capsize=4,
                    label=f'Spatial weight = {weight:g}')
    best = next(r for r in rows if r['candidate']['id'] == winner['id'])
    ax.scatter(winner['clusters'], best['iou'], marker='*', s=150,
               facecolor='white', edgecolor='black', linewidth=1.2, zorder=5,
               label='Selected setting')
    ax.set(xlabel='Number of clusters (k)', ylabel='Mean development IoU',
           xticks=sorted({r['candidate']['clusters'] for r in rows}), ylim=(0, None))
    ax.grid(axis='y', alpha=.2, linewidth=.6)
    ax.legend(frameon=False)
    return fig


def plot_dbscan(rows, winner):
    """Shared-scale heatmaps; identify spatial weight in axis labels, not titles."""
    weights = sorted({r['candidate']['spatial_weight'] for r in rows})
    eps_values = sorted({r['candidate']['eps'] for r in rows})
    mins = sorted({r['candidate']['min_samples'] for r in rows})
    fig, axes = plt.subplot_mosaic([['a', 'b']], figsize=(FIG_WIDTH, 3.4),
                                  layout='constrained')
    upper = max(r['iou'] for r in rows)
    for ax, weight in zip(axes.values(), weights):
        values = np.array([[next(r['iou'] for r in rows
                                 if r['candidate']['spatial_weight'] == weight
                                 and r['candidate']['eps'] == eps
                                 and r['candidate']['min_samples'] == count)
                            for eps in eps_values] for count in mins])
        im = ax.imshow(values, vmin=0, vmax=upper, cmap='YlGnBu', aspect='auto')
        for j, count in enumerate(mins):
            for i, eps in enumerate(eps_values):
                selected = (weight, eps, count) == (winner['spatial_weight'], winner['eps'], winner['min_samples'])
                value = values[j, i]
                label = f'{value:.4f}' if value == 0 or value >= .0001 else f'{value:.1e}'
                ax.text(i, j, label + (' *' if selected else ''), ha='center', va='center',
                        color='white' if value > upper * .55 else 'black', fontsize=9)
        ax.set(xticks=range(len(eps_values)), xticklabels=[f'{v:g}' for v in eps_values],
               yticks=range(len(mins)), yticklabels=mins,
               xlabel=f'Neighborhood radius (eps)\nSpatial weight = {weight:g}',
               ylabel='min_samples')
    fig.colorbar(im, ax=list(axes.values()), label='Mean development IoU', shrink=.85)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=['all', 'kmeans', 'hierarchical', 'dbscan'], default='all')
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    source = ROOT / 'runs/course50_200/selection'
    rows = json.loads((source / 'summary.json').read_text())
    winners = json.loads((source / 'frozen.json').read_text())['winners']
    with plt.rc_context(STYLE):
        for winner in winners:
            method = winner['method']
            if args.method not in ('all', method):
                continue
            subset = [r for r in rows if r['candidate']['method'] == method]
            fig = plot_dbscan(subset, winner) if method == 'dbscan' else plot_cluster_count(subset, winner)
            caption = (f'{method}: parameter selection for Gaussian → CLAHE → black-hat. '
                       'Mean development IoU over 50 physical images and three seeds; '
                       'annotation records are averaged within each physical image first. ')
            caption += ('Asterisk indicates the selected setting; both panels share the same color scale.'
                        if method == 'dbscan' else
                        'Error bars show ±1 population standard deviation across seeds, not confidence intervals. '
                        'The star marks the selected setting; lines connect tested configurations only.')
            save_figure(fig, args.output, f'{method}_parameter_selection', caption)
            print(f'Saved {method}: 600-dpi PNG, SVG and caption')


if __name__ == '__main__':
    main()
