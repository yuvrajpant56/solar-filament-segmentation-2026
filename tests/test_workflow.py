import json
import numpy as np
import pytest
from filament_mining import experiment as ex
from filament_mining.data import digest


def test_plan_run_select_evaluate_roundtrip(tmp_path,monkeypatch):
    y,x=np.indices((96,120));disk=(x-60)**2+(y-48)**2<35**2
    image=np.zeros(disk.shape,np.uint8);image[disk]=150;image[43:48,45:70]=30
    truth=np.zeros(disk.shape,bool);truth[43:48,45:70]=True
    raw=tmp_path/'raw';raw.mkdir();a=raw/'a';b=raw/'b';a.write_bytes(b'a');b.write_bytes(b'b')
    class FakeDataset:
        annotation_hash='synthetic'
        files={'a':a,'b':b}
        by_filename={'a':['r1','r2'],'b':['r3']}
        def __init__(self,root):pass
        def truth(self,key):return truth.copy()
    monkeypatch.setattr(ex,'Dataset',FakeDataset)
    monkeypatch.setattr(ex,'load_image',lambda _:image.copy())
    configs=[]
    for method in ['kmeans','hierarchical','dbscan']:
        c=dict(method=method,fit_pixels=100,max_fit_pixels=200,clusters=2,eps=.03,min_samples=3,spatial_weight=.15,preprocessing=dict(sigma=1.,clahe_clip=2.,clahe_tiles=4,blackhat_kernel=7,margin=0))
        c['id']=digest(c)[:12];configs.append(c)
    plan=dict(settings=dict(seeds=[2026],figures_per_task=0),annotation_hash='synthetic',development=['a'],evaluation=['b'],records=FakeDataset.by_filename,candidates=configs)
    plan['id']=digest(plan);path=tmp_path/'plan.json';ex.write_json(path,plan)
    for i in range(3):ex.run(raw,path,tmp_path/f'dev/task_{i}',i)
    ex.collect(path,tmp_path/'dev',tmp_path/'selection')
    frozen=tmp_path/'selection/frozen.json'
    assert len(json.loads(frozen.read_text())['winners'])==3
    for i in range(3):ex.run(raw,path,tmp_path/f'eval/task_{i}',i,'evaluation',frozen)
    ex.collect(path,tmp_path/'eval',tmp_path/'final','evaluation',frozen)
    assert len(json.loads((tmp_path/'final/summary.json').read_text()))==3
    # Changing a plan after generation cannot silently change an experiment.
    plan['settings']['seeds']=[1];ex.write_json(path,plan)
    with pytest.raises(ValueError,match='modified'):ex.run(raw,path,tmp_path/'changed',0)
