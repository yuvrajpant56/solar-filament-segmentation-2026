"""Immutable plans, task execution, record-aware scoring and audit artifacts."""
import hashlib
import itertools
import json
import random
import time
import csv
from pathlib import Path
import cv2
import numpy as np
from .data import Dataset, digest, load_image
from .preprocessing import pipeline, features
from .clustering import cluster, scores
from .sampling import fixed_subsets
from .tracking import Tracker
from .exports import export_bundle


def write_json(path,value):
    Path(path).write_text(json.dumps(value,indent=2,sort_keys=True)+'\n')


def safe_directory(path, dataset_root):
    path=Path(path).resolve();root=Path(dataset_root).resolve()
    raw=next((p for p in [root,*root.parents] if p.name=='raw'),root)
    if path==raw or path.is_relative_to(raw) or raw.is_relative_to(path):raise ValueError('Output overlaps raw dataset')
    if path.exists() and any(path.iterdir()):raise FileExistsError(f'Use a new output directory: {path}')
    path.mkdir(parents=True,exist_ok=True)
    return path


def prepare(root, output, settings):
    if not settings['seeds'] or len(set(settings['seeds'])) != len(settings['seeds']):
        raise ValueError('Need distinct seeds')
    if any(not isinstance(seed, int) or seed < 0 for seed in settings['seeds']):
        raise ValueError('Invalid seed')
    ds = Dataset(root)
    dev, evaluation = fixed_subsets(ds.by_filename, settings['development_count'],
                                    settings['evaluation_count'], settings['split_seed'])
    out = safe_directory(output, root)
    candidates=[]
    for margin,weight in itertools.product(settings['boundary_margins'],settings['spatial_weights']):
        for method in ('kmeans','hierarchical','dbscan'):
            params=([dict(clusters=k) for k in settings['clusters']] if method!='dbscan' else
                    [dict(eps=e,min_samples=m) for e,m in itertools.product(settings['eps'],settings['min_samples'])])
            for param in params:
                config=dict(method=method,spatial_weight=weight,fit_pixels=settings['fit_pixels'][method],max_fit_pixels=settings['max_fit_pixels'][method],preprocessing={**settings['preprocessing'],'margin':margin},**param)
                config['id']=digest(config)[:12];candidates.append(config)
    plan=dict(version=2,settings=settings,annotation_hash=ds.annotation_hash,development=dev,evaluation=evaluation,candidates=candidates,records={n: sorted(ds.by_filename[n]) for n in dev+evaluation},
              evaluation_status='Exploratory: earlier project experiments inspected this dataset; not a pristine independent test set.')
    plan['id']=digest(plan);write_json(out/'plan.json',plan)
    for phase, names in [('development', dev), ('evaluation', evaluation)]:
        (out/f'{phase}_images.txt').write_text('\n'.join(names)+'\n')
    tasks=[dict(candidate=c['id'],seed=s) for c in candidates for s in settings['seeds']]
    write_json(out/'tasks.json',tasks)
    print(f'{len(dev)} development images, {len(evaluation)} evaluation images; {len(candidates)} candidates, {len(tasks)} tasks')


def tasks_for(plan,frozen=None):
    candidates=plan['candidates'] if frozen is None else frozen['winners']
    return [(c,s) for c in candidates for s in plan['settings']['seeds']]


def plot_example(image,stages,pred,truth,path,title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,4,figsize=(16,8),constrained_layout=True)
    panels=[('Original',image),('Boundary extended',stages['extended']),('Gaussian',stages['gaussian']),('CLAHE',stages['clahe']),('Clustering input: '+stages.get('variant','combined'),stages['response']),('Clustering domain',stages['domain']),('Prediction',pred)]
    for ax,(label,array) in zip(axes.flat,panels):
        if array is None:
            ax.text(.5,.5,'Not applied',ha='center',va='center',transform=ax.transAxes)
        else:
            ax.imshow(array,cmap='gray',vmin=0,vmax=1 if array.dtype==bool else 255)
        ax.set_title(label)
    rgb=np.zeros((*truth.shape,3),np.uint8);rgb[pred&truth]=[30,200,60];rgb[pred&~truth]=[230,40,40];rgb[~pred&truth]=[30,90,255]
    axes.flat[-1].imshow(rgb);axes.flat[-1].set_title('Green TP / red FP / blue FN')
    for ax in axes.flat:ax.axis('off')
    fig.suptitle(title,fontsize=8);fig.savefig(path,dpi=100);plt.close(fig)


def run(root,plan_path,output,task_id,phase='development',frozen_path=None):
    plan=json.loads(Path(plan_path).read_text());stored_id=plan['id']
    if digest({k:v for k,v in plan.items() if k!='id'})!=stored_id:raise ValueError('Plan was modified')
    frozen=None
    if phase=='evaluation':
        if not frozen_path:raise ValueError('Evaluation requires frozen configuration')
        frozen=json.loads(Path(frozen_path).read_text())
        if frozen['plan_id']!=stored_id:raise ValueError('Frozen/plan mismatch')
        if any(c not in plan['candidates'] for c in frozen['winners']):raise ValueError('Unregistered configuration')
    tasks=tasks_for(plan,frozen)
    if not 0<=task_id<len(tasks):raise ValueError(f'task-id must be in 0..{len(tasks)-1}')
    config,seed=tasks[task_id];ds=Dataset(root)
    if ds.annotation_hash!=plan['annotation_hash']:raise ValueError('Annotation data changed')
    out=safe_directory(output,root);cv2.setNumThreads(1)
    import importlib.metadata as md
    manifest=dict(plan_id=stored_id,phase=phase,task_id=task_id,config=config,seed=seed,status='running',
                  source_hash=digest({p.name:p.read_text() for p in Path(__file__).parent.glob('*.py')}),frozen_hash=digest(frozen) if frozen else None,
                  versions={p:md.version(p) for p in ['numpy','scipy','scikit-learn','opencv-python-headless','pycocotools']})
    write_json(out/'manifest.json',manifest)
    rows=[];started=time.perf_counter();tracker=None;image_metrics=[]
    try:
        tracker = Tracker(out, f'{phase}-task-{task_id}', stored_id,
                          dict(phase=phase, seed=seed, **config, image_count=len(plan[phase])))
        manifest['tracking'] = tracker.details
        write_json(out/'manifest.json', manifest)
        for number,name in enumerate(plan[phase]):
            print(f'{number+1}/{len(plan[phase])} {name}',flush=True)
            image_started=time.perf_counter();record_start=len(rows)
            image=load_image(ds.files[name]);stages=pipeline(image,config['preprocessing'])
            x=features(stages['response'],stages['domain'],config['spatial_weight'])
            sample_seed=(seed+int(hashlib.sha256(name.encode()).hexdigest()[:8],16))%(2**32-1)
            export_this=number<plan['settings']['figures_per_task']
            result=cluster(x,config,sample_seed,return_labels=export_this)
            labels,info=result[:2]
            if export_this:
                label_map=np.full(image.shape,-2,dtype=np.int32)
                label_map[stages['domain']]=result[2]
            pred=np.zeros(image.shape,bool);pred[stages['domain']]=labels
            file_hash=hashlib.sha256(ds.files[name].read_bytes()).hexdigest()
            for j,record_id in enumerate(sorted(ds.by_filename[name])):
                truth=ds.truth(record_id)
                row=dict(file_name=name,image_id=record_id,image_sha256=file_hash,candidate=config['id'],seed=seed,
                         excluded_foreground=int((truth&~stages['domain']).sum()),disk_fraction=float(stages['disk'].mean()),**info,**scores(pred,truth))
                rows.append(row)
                if export_this and j==0:
                    export_bundle(out/'images'/f'image_{number+1:02d}',image,stages,pred,truth,label_map,
                                  dict(file_name=name,image_id=record_id,annotation_ids=[a['id'] for a in ds.annotations[record_id]] if hasattr(ds,'annotations') else [],
                                       available_image_ids=sorted(ds.by_filename[name]),config=config,seed=seed,pixel_sampling_seed=sample_seed,
                                       plan_id=stored_id,image_sha256=file_hash,phase=phase,clustering=info))
                    plot_example(image,stages,pred,truth,out/f'example_{number+1:02d}.png',f'{name} / record {record_id} / {config["id"]}')
            fields=sorted({k for r in rows for k in r})
            with (out/'metrics.csv').open('w',newline='') as stream:
                w=csv.DictWriter(stream,fieldnames=fields);w.writeheader();w.writerows(rows)
            current=rows[record_start:]
            means={k:float(np.mean([r[k] for r in current])) for k in ['iou','dice','precision','recall']}
            image_metrics.append(means)
            tracker.log_image(number+1, name, means, time.perf_counter()-image_started, info,
                              out/f'example_{number+1:02d}.png')
        summary={k:float(np.mean([r[k] for r in image_metrics])) for k in ['iou','dice','precision','recall']}
        write_json(out/'summary.json',summary)
        manifest.update(status='complete',seconds=time.perf_counter()-started,images=len(plan[phase]))
        write_json(out/'manifest.json',manifest)
        tracker.finish(summary, [out/'metrics.csv',out/'summary.json',out/'manifest.json',Path(plan_path)], manifest['seconds'])
    except Exception as exc:
        if tracker: tracker.abort()
        manifest.update(status='failed',error=str(exc));write_json(out/'manifest.json',manifest);raise
    write_json(out/'manifest.json',manifest)


def collect(plan_path,runs,output,phase='development',frozen_path=None):
    plan=json.loads(Path(plan_path).read_text())
    if digest({k:v for k,v in plan.items() if k!='id'})!=plan['id']:raise ValueError('Plan was modified')
    frozen=json.loads(Path(frozen_path).read_text()) if frozen_path else None
    if phase=='evaluation' and (not frozen or frozen['plan_id']!=plan['id']):raise ValueError('Matching frozen file required')
    expected=tasks_for(plan,frozen if phase=='evaluation' else None)
    by_task={}; source_hashes=set()
    for path in Path(runs).glob('*/manifest.json'):
        m=json.loads(path.read_text())
        if m['plan_id']!=plan['id'] or m['phase']!=phase:continue
        source_hashes.add(m['source_hash'])
        if phase=='evaluation' and m['frozen_hash']!=digest(frozen):raise ValueError('Mixed frozen configurations')
        task=m['task_id']
        if task in by_task:raise ValueError('Duplicate task output')
        if not 0<=task<len(expected):raise ValueError('Unknown task')
        config,seed=expected[task]
        if m['status']!='complete' or m['config']!=config or m['seed']!=seed:raise ValueError('Incomplete or mismatched task')
        rows=list(csv.DictReader((path.parent/'metrics.csv').open()))
        if {r['file_name'] for r in rows}!=set(plan[phase]):raise ValueError('Incomplete image coverage')
        pairs={(r['file_name'],r['image_id']) for r in rows}
        expected_pairs={(n,str(i)) for n in plan[phase] for i in plan['records'][n]}
        if len(pairs)!=len(rows) or pairs!=expected_pairs:raise ValueError('Duplicate or missing record metrics')
        by_task[task]=rows
    if len(source_hashes)>1:raise ValueError('Mixed source versions across tasks')
    if set(by_task)!=set(range(len(expected))):raise ValueError(f'Expected {len(expected)} complete tasks, found {len(by_task)}')
    out=Path(output)
    if "raw" in out.resolve().parts:raise ValueError("Summary cannot be inside raw data")
    if out.exists() and any(out.iterdir()):raise FileExistsError('Use new summary directory')
    out.mkdir(parents=True,exist_ok=True)
    results=[]
    for candidate in (plan['candidates'] if phase=='development' else frozen['winners']):
        per_seed=[]
        for task,(c,seed) in enumerate(expected):
            if c['id']!=candidate['id']:continue
            rows=by_task[task]
            values={k:float(np.mean([np.mean([float(r[k]) for r in rows if r['file_name']==n]) for n in plan[phase]])) for k in ['iou','dice','precision','recall']}
            per_seed.append(values)
        results.append(dict(candidate=candidate,**{k:float(np.mean([r[k] for r in per_seed])) for k in per_seed[0]},iou_seed_std=float(np.std([r['iou'] for r in per_seed]))))
    write_json(out/'summary.json',results)
    if phase=='development':
        variants=sorted({r['candidate']['preprocessing'].get('variant','combined') for r in results})
        winners=[]
        for variant in variants:
            for method in ['kmeans','hierarchical','dbscan']:
                eligible=[r for r in results if r['candidate']['method']==method and r['candidate']['preprocessing'].get('variant','combined')==variant]
                winners.append(max(eligible,key=lambda r:(r['iou'],-r['iou_seed_std'],r['candidate']['id']))['candidate'])
        write_json(out/'frozen.json',dict(plan_id=plan['id'],winners=winners,selection='Highest mean development IoU across physical images and seeds; no evaluation scores used'))
    tracker=Tracker(out, f'{phase}-comparison', plan['id'], dict(phase=phase, aggregation='records -> physical images -> seeds'))
    tracker.comparison(results)
    tracker.finish({}, [out/'summary.json'] + ([out/'frozen.json'] if phase=='development' else []), 0)
    write_json(out/'collection_manifest.json',dict(plan_id=plan['id'],phase=phase,status='complete',tracking=tracker.details))
    print(f'Saved {phase} summary to {out}')
