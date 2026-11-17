import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
import pytest
from filament_mining.sampling import fixed_subsets
from filament_mining.tracking import Tracker
from filament_mining.runner import completed_task
from filament_mining.data import digest


def filenames():
    return [f'{year}{month:02d}{day:02d}000000Ah.jpeg'
            for year in range(2011,2014) for month in range(1,13) for day in range(1,21)]


def test_exact_disjoint_temporal_subsets_reproducible():
    names=filenames()
    dev,ev=fixed_subsets(names)
    assert len(dev)==50 and len(ev)==200
    assert not set(dev)&set(ev)
    assert not {n[:6] for n in dev}&{n[:6] for n in ev}
    assert (dev,ev)==fixed_subsets(reversed(names))
    assert (dev,ev)!=fixed_subsets(names,seed=2027)


def test_impossible_subset_errors():
    with pytest.raises(ValueError):fixed_subsets(filenames()[:20])
    with pytest.raises(ValueError):fixed_subsets(['20110101000000Ah.jpeg']*300)
    with pytest.raises(ValueError):fixed_subsets(['nondated.jpeg'])
    with pytest.raises(ValueError):fixed_subsets(filenames(),development_count=0)


def test_tracking_disabled_needs_no_sdk(tmp_path,monkeypatch):
    monkeypatch.setenv('WANDB_MODE','disabled')
    tracker=Tracker(tmp_path,'test','group',{'phase':'development'})
    tracker.finish({},[],0)
    assert tracker.run is None


def test_tracking_whitelists_config_and_does_not_store_api_key(tmp_path,monkeypatch):
    calls={}
    class Run:
        id='fake-id';url='https://example.invalid/run';summary={}
        def log(self,*a,**kw):calls.setdefault('logs',[]).append((a,kw))
        def log_artifact(self,*a):pass
        def finish(self,**kw):calls['finished']=True
    class Artifact:
        def __init__(self,*a,**kw):pass
        def add_file(self,*a,**kw):pass
    def init(**kw):calls['init']=kw;return Run()
    monkeypatch.setitem(sys.modules,'wandb',SimpleNamespace(init=init,Artifact=Artifact,Table=lambda **kw:kw))
    monkeypatch.setenv('WANDB_MODE','online');monkeypatch.setenv('WANDB_API_KEY','synthetic-test-secret')
    t=Tracker(tmp_path,'test','group',dict(phase='development',clusters=3))
    t.log_image(1,'sample.jpeg',{'iou':.5},1,dict(clusters_found=3,degenerate=False,fit_pixels=20,total_pixels=100),tmp_path/'absent.png')
    t.finish({'iou':.5},[],1)
    assert 'synthetic-test-secret' not in json.dumps(calls)
    assert 'synthetic-test-secret' not in json.dumps(t.details)
    assert calls['finished']
    assert t.run.summary['mean/iou']==.5


def test_runner_resume_checks_source_and_status(tmp_path,monkeypatch):
    import filament_mining.runner as runner
    monkeypatch.setenv('WANDB_MODE','disabled')
    plan={'id':'plan'};config={'id':'c'}
    assert not completed_task(tmp_path/'missing',plan,'development',0,config,1,None)
    out=tmp_path/'task';out.mkdir()
    source=digest({p.name:p.read_text() for p in Path(runner.__file__).parent.glob('*.py')})
    m=dict(plan_id='plan',phase='development',task_id=0,config=config,seed=1,
           source_hash=source,frozen_hash=None,status='complete')
    (out/'manifest.json').write_text(json.dumps(m));(out/'metrics.csv').write_text('test');(out/'summary.json').write_text('{}')
    assert completed_task(out,plan,'development',0,config,1,None)
    m['status']='failed';(out/'manifest.json').write_text(json.dumps(m))
    with pytest.raises(RuntimeError,match='Incomplete'):completed_task(out,plan,'development',0,config,1,None)
