"""Stage 3 sampled intensity-clustering comparison."""
import json
import random
import cv2
import numpy as np
from filament_mining.exploration import common_parser, inputs, safe_output, write_csv
from filament_mining.dataset import load_image
from filament_mining.preprocessing import preprocess
from filament_mining.clustering import refined_disk, segment, segment_sampled, metrics
from filament_mining.visualization import plt


def main():
    parser = common_parser(__doc__)
    parser.add_argument('--sample-size', type=int, default=5, help='Development images; 0 means all development images')
    parser.add_argument('--fit-pixels', type=int, default=2000)
    parser.add_argument('--clusters', type=int, default=3)
    parser.add_argument('--method', choices=['kmeans','hierarchical','dbscan'], default='kmeans')
    parser.add_argument('--split', choices=['development','holdout'], default='development')
    parser.add_argument('--eps', type=float, default=0.02)
    parser.add_argument('--min-samples', type=int, default=20)
    args = parser.parse_args()
    if args.sample_size < 0:
        parser.error('sample-size must be nonnegative')
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Choose a new output folder')
    index, files = inputs(args)
    if index.issues:
        raise ValueError(index.issues)
    names = sorted(index.by_filename)
    random.Random(args.seed).shuffle(names)
    split = max(1, len(names)//5)
    holdout, development = names[:split], names[split:]
    pool = development if args.split == 'development' else holdout
    selected = pool[:args.sample_size] if args.sample_size else pool
    safe_output(args.output, args.dataset_root)
    (args.output/'figures').mkdir()
    (args.output/'run.json').write_text(json.dumps({'parameters':vars(args), 'holdout':holdout, 'development':development, 'selected':selected, 'opencv':cv2.__version__}, default=str, indent=2))
    cv2.setNumThreads(1)
    rows = []
    for n, name in enumerate(selected):
        print(f'{n+1}/{len(selected)}: {name}', flush=True)
        image = load_image(files[name])
        disk, threshold = refined_disk(image)
        variants = preprocess(image)
        fig, axes = plt.subplots(2, 3, figsize=(12,8), constrained_layout=True) if n < 5 else (None,None)
        if fig:
            axes.flat[0].imshow(image,cmap='gray'); axes.flat[0].contour(disk,levels=[.5],colors=['red']); axes.flat[0].set_title('Original + estimated disk')
        for j, variant in enumerate(['original','gaussian','clahe','black_hat','gaussian_clahe_black_hat']):
            options = dict(seed=args.seed,clusters=args.clusters,fit_pixels=args.fit_pixels,bright='black_hat' in variant)
            if args.method == 'kmeans':
                predicted, centers = segment(variants[variant],disk,**options)
            else:
                predicted, centers = segment_sampled(variants[variant],disk,method=args.method,eps=args.eps,min_samples=args.min_samples,**options)
            for record_id in sorted(index.by_filename[name]):
                record=index.images[record_id]
                if (record['height'],record['width']) != image.shape:
                    raise ValueError('Annotation dimensions mismatch')
                truth=np.zeros(image.shape,bool)
                for annotation in index.by_image[record_id]:
                    truth |= index.decode(annotation).astype(bool)
                rows.append(dict(method=args.method,file_name=name,image_id=record_id,variant=variant,threshold=threshold,disk_fraction=float(disk.mean()),excluded_foreground=int((truth & ~disk).sum()),centers=json.dumps(centers),**metrics(predicted,truth)))
            if fig:
                axes.flat[j+1].imshow(predicted,cmap='gray',vmin=0,vmax=1); axes.flat[j+1].set_title(variant)
        if fig:
            for ax in axes.flat: ax.axis('off')
            fig.suptitle(name);fig.savefig(args.output/'figures'/f'sample_{n+1:02d}.png',dpi=120);plt.close(fig)
        write_csv(args.output/'metrics.csv',rows,list(rows[0]))
    summary={}
    for variant in sorted({r['variant'] for r in rows}):
        # Equal weight per physical image, averaging separate records first.
        summary[variant]={metric:float(np.mean([np.mean([r[metric] for r in rows if r['variant']==variant and r['file_name']==name]) for name in selected])) for metric in ['iou','dice','precision','recall']}
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
