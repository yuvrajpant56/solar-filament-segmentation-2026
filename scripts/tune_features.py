"""Development-only feature search, then frozen-config fresh holdout evaluation."""
import argparse
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from filament_mining.exploration import common_parser, inputs, safe_output, write_csv
from filament_mining.dataset import load_image
from filament_mining.clustering import refined_disk, metrics
from filament_mining.features import feature_maps, predict_features, candidate_configs
from filament_mining.visualization import plt


def aggregate(rows):
    result={}
    for config in sorted({r['config'] for r in rows}):
        subset=[r for r in rows if r['config']==config]
        names=sorted({r['file_name'] for r in subset})
        result[config]={metric:float(np.mean([np.mean([r[metric] for r in subset if r['file_name']==name]) for name in names])) for metric in ('iou','dice','precision','recall')}
        result[config]['degenerate_images']=sum(any(r['degenerate'] for r in subset if r['file_name']==name) for name in names)
    return result


def error_figure(image, truth, prediction, title, path):
    # Separate record: never merge different annotators in an error display.
    rgb=np.zeros((*truth.shape,3),np.uint8)
    rgb[prediction & truth]=[40,200,70]
    rgb[prediction & ~truth]=[230,50,50]
    rgb[~prediction & truth]=[40,100,255]
    fig,axes=plt.subplots(1,3,figsize=(12,4),constrained_layout=True)
    axes[0].imshow(image,cmap='gray');axes[0].contour(truth,levels=[.5],colors=['cyan'],linewidths=.5);axes[0].set_title('Original + annotation')
    axes[1].imshow(prediction,cmap='gray');axes[1].set_title('Predicted foreground')
    axes[2].imshow(rgb);axes[2].set_title('Green: TP | Red: FP | Blue: FN')
    for ax in axes:ax.axis('off')
    fig.suptitle(title,fontsize=8);fig.savefig(path,dpi=120);plt.close(fig)


def main():
    p=common_parser(__doc__)
    p.add_argument('--mode',choices=['tune','evaluate'],default='tune')
    p.add_argument('--split-manifest',type=Path,default=Path('reports/stage3/development/kmeans/run.json'))
    p.add_argument('--history-root',type=Path,default=Path('reports'))
    p.add_argument('--frozen',type=Path)
    p.add_argument('--sample-size',type=int,default=5,help='0 selects all available images')
    p.add_argument('--analysis-size',type=int,default=512)
    p.add_argument('--fit-pixels',type=int,default=2000)
    args=p.parse_args()
    if args.sample_size<0:p.error('sample-size must be nonnegative')
    if args.output.exists() and any(args.output.iterdir()):p.error('Choose an empty output directory')
    split=json.loads(args.split_manifest.read_text())
    if set(split['development']) & set(split['holdout']):raise ValueError('Overlapping split')
    index,files=inputs(args)
    if index.issues:raise ValueError(index.issues)
    cv2.setNumThreads(1)
    if args.mode=='tune':
        configs=candidate_configs();pool=split['development'];frozen=None
    else:
        if not args.frozen:p.error('--frozen is required for evaluation')
        frozen=json.loads(args.frozen.read_text())
        if frozen['development']!=split['development'] or frozen['holdout']!=split['holdout']:
            raise ValueError('Frozen configuration belongs to a different split')
        args.analysis_size=frozen['analysis_size'];args.fit_pixels=frozen['fit_pixels'];args.seed=frozen['seed']
        configs=frozen['evaluation_configs']
        used=set()
        # Previously viewed Stage 3 holdout plus every recorded feature evaluation.
        for path in args.history_root.rglob('run.json'):
            previous=json.loads(path.read_text())
            if previous.get('parameters',{}).get('split')=='holdout':used.update(previous['selected'])
        for path in args.history_root.rglob('evaluation_manifest.json'):
            used.update(json.loads(path.read_text())['selected'])
        pool=[name for name in frozen['holdout'] if name not in used]
    selected=pool[:args.sample_size] if args.sample_size else pool
    if not selected:raise ValueError('No eligible images remain')
    safe_output(args.output,args.dataset_root);(args.output/'figures').mkdir()
    manifest={'parameters':vars(args),'selected':selected,'configs':configs,'analysis_size':args.analysis_size,'fit_pixels':args.fit_pixels,
              'seed':args.seed,'development':split['development'],'holdout':split['holdout']}
    if frozen:manifest['frozen_sha256']=hashlib.sha256(args.frozen.read_bytes()).hexdigest()
    (args.output/('evaluation_manifest.json' if frozen else 'tuning_manifest.json')).write_text(json.dumps(manifest,default=str,indent=2))
    rows=[]
    for n,name in enumerate(selected):
        print(f'{args.mode} {n+1}/{len(selected)}: {name}',flush=True)
        image=load_image(files[name]);disk,threshold=refined_disk(image)
        maps,region=feature_maps(image,disk,args.analysis_size)
        records=sorted(index.by_filename[name])
        for config in configs:
            pred,info=predict_features(maps,region,disk,config,args.seed,args.fit_pixels)
            for j,record_id in enumerate(records):
                record=index.images[record_id]
                if image.shape!=(record['height'],record['width']):raise ValueError('Annotation shape mismatch')
                truth=np.zeros(image.shape,bool)
                for ann in index.by_image[record_id]:truth|=index.decode(ann).astype(bool)
                rows.append(dict(config=config['name'],file_name=name,image_id=record_id,disk_threshold=threshold,excluded_foreground=int((truth&~disk).sum()),**info,**metrics(pred,truth)))
                if n<3 and j==0:
                    error_figure(image,truth,pred,f"{name} | record {record_id} | {config['name']}",args.output/'figures'/f'{n+1:02d}_{config["name"]}.png')
            print('  '+config['name'],flush=True)
        # Normalize metadata keys for all-noise failures.
        fields=sorted({key for row in rows for key in row})
        write_csv(args.output/'metrics.csv',rows,fields)
    summary=aggregate(rows)
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2))
    if not frozen:
        winner=max(configs,key=lambda c:summary[c['name']]['iou'])
        evaluation=[winner]+[c for c in configs[:2] if c['name']!=winner['name']]
        (args.output/'frozen.json').write_text(json.dumps(dict(winner=winner,evaluation_configs=evaluation,analysis_size=args.analysis_size,fit_pixels=args.fit_pixels,seed=args.seed,development=split['development'],holdout=split['holdout'],tuning_images=selected,selection_rule='Highest mean development IoU; records averaged within physical image first'),indent=2))
        print('Frozen winner: '+winner['name'])
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
