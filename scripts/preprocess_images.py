"""Stage 2: stream training images, compare preprocessing, audit disk coverage."""
import json
from pathlib import Path
import cv2
import numpy as np
from filament_mining.dataset import load_image
from filament_mining.exploration import common_parser, inputs, sample_keys, safe_output, write_csv
from filament_mining.preprocessing import estimate_disk, preprocess, intensity_statistics
from filament_mining.visualization import plot_preprocessing, plt


def main():
    parser = common_parser(__doc__)
    parser.add_argument('--sample-size', type=int, default=5, help='Physical training images; 0 selects all')
    parser.add_argument('--disk-threshold', type=int, default=20)
    parser.add_argument('--sigma', type=float, default=1.0)
    parser.add_argument('--kernel-size', type=int, default=31)
    parser.add_argument('--clip-limit', type=float, default=2.0)
    parser.add_argument('--grid-size', type=int, default=8)
    parser.add_argument('--figure-limit', type=int, default=5, help='Maximum figures even when processing all images')
    args = parser.parse_args()
    if args.figure_limit < 0:
        parser.error('figure-limit must be nonnegative')
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Output is not empty; choose a new directory')
    index, files = inputs(args)
    if index.issues:
        raise ValueError(index.issues)
    selected = sample_keys(index.by_filename, args.sample_size, args.seed)
    safe_output(args.output, args.dataset_root)
    (args.output / 'figures').mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    statistics, coverage, provenance, issues = [], [], [], []
    for n, filename in enumerate(selected):
        print(f'[{n+1}/{len(selected)}] {filename}', flush=True)
        image = load_image(files[filename])
        try:
            disk = estimate_disk(image, args.disk_threshold)
        except ValueError as exc:
            issues.append(f'{filename}: disk extraction failed: {exc}')
            continue
        fraction = float(disk.mean())
        if not 0.4 <= fraction <= 0.9 or disk[0].any() or disk[-1].any() or disk[:,0].any() or disk[:,-1].any():
            issues.append(f'{filename}: suspicious disk fraction/border contact ({fraction:.4f})')
        record_ids = sorted(index.by_filename[filename])
        display_id = record_ids[0]
        display_mask = None
        for record_id in record_ids:
            record = index.images[record_id]
            if image.shape != (record['height'], record['width']):
                raise ValueError(f'Image/annotation dimensions disagree: {record_id}')
            foreground = np.zeros(image.shape, dtype=bool)
            for ann in index.by_image[record_id]:
                foreground |= index.decode(ann).astype(bool)
            excluded = int(np.count_nonzero(foreground & ~disk))
            total = int(foreground.sum())
            coverage.append({'file_name': filename, 'image_id': record_id, 'foreground_pixels': total,
                             'excluded_pixels': excluded, 'excluded_fraction': excluded / total if total else 0})
            if excluded:
                issues.append(f'{filename}, record {record_id}: disk excludes {excluded}/{total} foreground pixels')
            if record_id == display_id:
                display_mask = foreground
        variants = preprocess(image, sigma=args.sigma, kernel_size=args.kernel_size,
                              clip_limit=args.clip_limit, grid_size=args.grid_size)
        for region, mask in [('full_frame', np.ones(image.shape, bool)), ('estimated_disk', disk)]:
            baseline = intensity_statistics(image, mask)
            for name, array in variants.items():
                stats = intensity_statistics(array, mask)
                statistics.append({'file_name': filename, 'variant': name, 'region': region,
                                   'disk_fraction': fraction, **stats,
                                   'mean_change': stats['mean'] - baseline['mean'],
                                   'std_change': stats['std'] - baseline['std']})
        provenance.append({'file_name': filename, 'display_image_id': display_id,
                           'checked_image_ids': record_ids,
                           'display_annotation_ids': [a['id'] for a in index.by_image[display_id]]})
        if n < args.figure_limit:
            fig = plot_preprocessing(variants, disk, display_mask, f'{filename} | COCO record {display_id}')
            fig.savefig(args.output / 'figures' / f'sample_{n+1:02d}.png', dpi=120)
            plt.close(fig)
    if statistics:
        write_csv(args.output / 'preprocessing_statistics.csv', statistics, list(statistics[0]))
    if coverage:
        write_csv(args.output / 'disk_annotation_coverage.csv', coverage, list(coverage[0]))
    (args.output / 'run.json').write_text(json.dumps({'parameters': vars(args), 'opencv': cv2.__version__,
        'numpy': np.__version__, 'selected_filenames': selected, 'samples': provenance, 'issues': issues}, default=str, indent=2)+'\n')
    findings = ['# Stage 2 findings', '', f'Processed {len(provenance)} of {len(selected)} selected training images.',
        'Each figure uses one annotation record. Coverage checks keep all records separate.',
        'Normalization stretches the full-frame range; it changes nothing when that range is already 0–255.',
        'Gaussian smoothing reduces local variation. CLAHE changes local contrast.',
        'Black-hat is a bright response to dark structures, not an enhanced original intensity image.',
        'The disk mask is a threshold-and-contour estimate. It may include the faint outer halo and have an irregular edge; annotation coverage alone does not validate the solar limb. It is not applied to the processed images.',
        'Histograms use estimated disk pixels; CSV statistics include both disk and full frame.',
        'These comparisons do not establish improved segmentation performance.', '', '## Checks']
    findings += issues or ['No disk coverage or heuristic quality warnings in the sampled records.']
    (args.output / 'preprocessing_findings.md').write_text('\n\n'.join(findings)+'\n')
    print(f'Saved results to {args.output}; {len(issues)} warnings', flush=True)
    if len(provenance) != len(selected):
        raise SystemExit('Some disk extractions failed; see run.json')


if __name__ == '__main__':
    main()
