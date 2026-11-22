"""Regenerate separate images for one completed task without rerunning its study."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from filament_mining.data import Dataset,load_image
from filament_mining.preprocessing import pipeline,features
from filament_mining.clustering import cluster,scores
from filament_mining.experiment import safe_directory
from filament_mining.exports import export_bundle


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-root',required=True,type=Path)
    p.add_argument('--task',required=True,type=Path,help='Completed task folder containing manifest.json and metrics.csv')
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--filename',help='Defaults to the first image in task metrics')
    p.add_argument('--image-id',help='Defaults to first sorted annotation record for the filename')
    args=p.parse_args()
    m=json.loads((args.task/'manifest.json').read_text())
    if m['status']!='complete':raise ValueError('Choose a completed task')
    rows=list(csv.DictReader((args.task/'metrics.csv').open()))
    if not rows:raise ValueError('Empty task metrics')
    filename=args.filename or rows[0]['file_name']
    ds=Dataset(args.dataset_root)
    if filename not in ds.by_filename:raise ValueError('Unknown training filename')
    record_id=args.image_id or sorted(ds.by_filename[filename])[0]
    saved=[r for r in rows if r['file_name']==filename and r['image_id']==str(record_id)]
    if len(saved)!=1:raise ValueError('Choose a filename/record evaluated by this task')
    image_hash=hashlib.sha256(ds.files[filename].read_bytes()).hexdigest()
    if image_hash!=saved[0]['image_sha256']:raise ValueError('Image differs from original task')
    out=safe_directory(args.output,args.dataset_root)
    cv2.setNumThreads(1)
    image=load_image(ds.files[filename]);stages=pipeline(image,m['config']['preprocessing'])
    f=features(stages['response'],stages['domain'],m['config']['spatial_weight'])
    seed=(m['seed']+int(hashlib.sha256(filename.encode()).hexdigest()[:8],16))%(2**32-1)
    binary,info,labels=cluster(f,m['config'],seed,return_labels=True)
    pred=np.zeros(image.shape,bool);pred[stages['domain']]=binary
    label_map=np.full(image.shape,-2,np.int32);label_map[stages['domain']]=labels
    truth=ds.truth(record_id);metrics=scores(pred,truth)
    if any(metrics[k]!=int(saved[0][k]) for k in ['tp','fp','fn']):
        raise ValueError('Recreated prediction does not match saved counts. Use the original software versions; no figures exported.')
    export_bundle(out,image,stages,pred,truth,label_map,dict(file_name=filename,image_id=record_id,
        annotation_ids=[a['id'] for a in ds.annotations[record_id]],available_image_ids=sorted(ds.by_filename[filename]),
        config=m['config'],seed=m['seed'],pixel_sampling_seed=seed,plan_id=m['plan_id'],phase=m['phase'],
        image_sha256=image_hash,clustering=info,regenerated_from=str(args.task),saved_confusion_counts_match=True))
    print(f'Saved separate images and properties to {out}')


if __name__=='__main__':main()
