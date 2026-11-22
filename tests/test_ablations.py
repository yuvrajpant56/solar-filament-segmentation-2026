import importlib.util
from pathlib import Path
import json
import cv2
import numpy as np
import pytest
from filament_mining.preprocessing import pipeline
from filament_mining.clustering import cluster


@pytest.mark.parametrize('variant',['original','gaussian','clahe','blackhat'])
def test_independent_filter_and_unmodified_input(variant):
    y,x=np.indices((96,120));a=np.zeros((96,120),np.uint8)
    a[(x-60)**2+(y-48)**2<35**2]=150;a[43:48,45:70]=30
    before=a.copy();c=dict(sigma=1.,clahe_clip=2.,clahe_tiles=4,blackhat_kernel=7,margin=0,variant=variant)
    s=pipeline(a,c)
    if variant=='original':expected=a
    elif variant=='gaussian':expected=cv2.GaussianBlur(s['extended'],(0,0),sigmaX=1.)
    elif variant=='clahe':expected=cv2.createCLAHE(clipLimit=2.,tileGridSize=(4,4)).apply(s['extended'])
    else:expected=cv2.morphologyEx(s['extended'],cv2.MORPH_BLACKHAT,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)))
    assert np.array_equal(s['response'],expected) and np.array_equal(a,before)
    if variant!='gaussian':assert s['gaussian'] is None
    if variant!='clahe':assert s['clahe'] is None


@pytest.mark.parametrize('method',['kmeans','hierarchical','dbscan'])
def test_foreground_polarity(method):
    x=np.zeros((200,3),np.float32);x[100:,0]=1
    c=dict(method=method,fit_pixels=100,max_fit_pixels=300,clusters=2,eps=.1,min_samples=3)
    dark,_=cluster(x,{**c,'preprocessing':{'variant':'original'}},2026)
    bright,_=cluster(x,{**c,'preprocessing':{'variant':'blackhat'}},2026)
    assert dark[:100].all() and not dark[100:].any()
    assert np.array_equal(dark,~bright)


def test_ablation_plan_same_images_and_seeds():
    root=Path(__file__).parents[1]
    spec=importlib.util.spec_from_file_location('ablations',root/'scripts/prepare_ablations.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    base=json.loads((root/'splits/course_v1/plan.json').read_text());p=mod.build_plan(base)
    for key in ['development','evaluation','records','annotation_hash','settings']:assert p[key]==base[key]
    assert len(p['candidates'])==96
    assert len({c['id'] for c in p['candidates']})==96


def test_selection_keeps_one_winner_per_variant_and_method(tmp_path):
    import csv
    from filament_mining.data import digest
    from filament_mining.experiment import collect,write_json
    candidates=[]
    for variant in ['original','gaussian','clahe','blackhat']:
        for method in ['kmeans','hierarchical','dbscan']:
            for setting in [1,2]:
                c=dict(method=method,setting=setting,preprocessing={'variant':variant})
                c['id']=digest(c)[:12];candidates.append(c)
    plan=dict(candidates=candidates,settings={'seeds':[2026]},development=['a'],records={'a':['r']})
    plan['id']=digest(plan);write_json(tmp_path/'plan.json',plan)
    for i,c in enumerate(candidates):
        out=tmp_path/'runs'/f'task_{i}';out.mkdir(parents=True)
        write_json(out/'manifest.json',dict(plan_id=plan['id'],phase='development',source_hash='same',task_id=i,status='complete',config=c,seed=2026))
        row=dict(file_name='a',image_id='r',**{k:c['setting']/10 for k in ['iou','dice','precision','recall']})
        with (out/'metrics.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(row));writer.writeheader();writer.writerow(row)
    collect(tmp_path/'plan.json',tmp_path/'runs',tmp_path/'selection')
    winners=json.loads((tmp_path/'selection/frozen.json').read_text())['winners']
    assert len(winners)==12 and all(c['setting']==2 for c in winners)
    assert len({(c['method'],c['preprocessing']['variant']) for c in winners})==12


def test_gaussian_clahe_sequence_and_fixed_plan():
    y,x=np.indices((96,120));a=np.zeros((96,120),np.uint8)
    a[(x-60)**2+(y-48)**2<35**2]=150;a[43:48,45:70]=30
    before=a.copy()
    c=dict(sigma=1.,clahe_clip=2.,clahe_tiles=4,blackhat_kernel=7,margin=0,variant='gaussian_clahe')
    s=pipeline(a,c)
    expected=cv2.createCLAHE(clipLimit=2.,tileGridSize=(4,4)).apply(cv2.GaussianBlur(s['extended'],(0,0),sigmaX=1.))
    assert np.array_equal(s['response'],expected)
    assert np.array_equal(s['clahe'],expected)
    assert np.array_equal(a,before)
    assert s['response'].shape==a.shape and s['response'].dtype==np.uint8
    root=Path(__file__).parents[1]
    base=json.loads((root/'splits/course_v1/plan.json').read_text())
    p=json.loads((root/'splits/gaussian_clahe_v1/plan.json').read_text())
    from filament_mining.data import digest
    assert p['id']==digest({k:v for k,v in p.items() if k!='id'})
    for key in ['development','evaluation','records','annotation_hash','settings']:assert p[key]==base[key]
    assert len(p['candidates'])==24
    assert all(c['preprocessing']['variant']=='gaussian_clahe' for c in p['candidates'])


@pytest.mark.parametrize('method',['kmeans','hierarchical','dbscan'])
def test_gaussian_clahe_selects_dark_foreground(method):
    x=np.zeros((200,3),np.float32);x[100:,0]=1
    c=dict(method=method,fit_pixels=100,max_fit_pixels=300,clusters=2,eps=.1,min_samples=3,preprocessing={'variant':'gaussian_clahe'})
    pred,_=cluster(x,c,2026)
    assert pred[:100].all() and not pred[100:].any()
