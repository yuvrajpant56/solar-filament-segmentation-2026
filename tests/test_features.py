import numpy as np
import pytest
from filament_mining.features import feature_maps, predict_features, candidate_configs


def fixture():
    a=np.full((64,80),160,np.uint8);a[20:26,12:62]=20
    return a,np.ones(a.shape,bool)


def test_maps_and_no_mutation():
    a,d=fixture();copy=a.copy();f,r=feature_maps(a,d,32)
    assert f.shape==(32,32,6) and np.isfinite(f).all()
    assert f.min()>=0 and f.max()<=1
    assert f[0,0,4]==0 and f[-1,-1,4]==1
    assert np.array_equal(a,copy)


@pytest.mark.parametrize('method',['kmeans','hierarchical','dbscan'])
def test_deterministic_native_alignment(method):
    a,d=fixture();f,r=feature_maps(a,d,64)
    c=dict(method=method,weights=[1,0,0,0,0,0],clusters=2,target='dark',eps=.01,min_samples=2)
    p,info=predict_features(f,r,d,c,fit_pixels=1000)
    q,_=predict_features(f,r,d,c,fit_pixels=1000)
    assert p.dtype==bool and p.shape==a.shape and np.array_equal(p,q)
    assert p[22,35] and not p[0,0]


def test_all_noise_and_invalid():
    a,d=fixture();f,r=feature_maps(a,d,32)
    c=dict(method='dbscan',weights=[1]*6,min_samples=1001)
    p,info=predict_features(f,r,d,c,fit_pixels=1000)
    assert not p.any() and info['degenerate']
    with pytest.raises(ValueError):feature_maps(a,d,0)
    with pytest.raises(ValueError):predict_features(f,r,d,dict(method='kmeans',weights=[-1]*6))


def test_candidates_unique():
    cs=candidate_configs()
    assert len({c['name'] for c in cs})==len(cs)
    assert {c['method'] for c in cs}=={'kmeans','hierarchical','dbscan'}


def test_disk_exclusions_preserved_after_resize():
    a,d=fixture();d[:10]=False
    f,r=feature_maps(a,d,32)
    c=dict(method='kmeans',weights=[1,0,0,0,0,0],clusters=2,target='dark')
    p,_=predict_features(f,r,d,c,fit_pixels=500)
    assert not p[~d].any()


def test_record_averaging_weights_each_physical_image_equally():
    import importlib.util
    from pathlib import Path
    spec=importlib.util.spec_from_file_location('tune_features',Path(__file__).parents[1]/'scripts/tune_features.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    rows=[]
    for name,score in [('a',1.),('a',1.),('b',0.)]:
        rows.append(dict(config='x',file_name=name,degenerate=False,iou=score,dice=score,precision=score,recall=score))
    assert module.aggregate(rows)['x']['iou']==.5
