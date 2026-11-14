import numpy as np
import pytest
from filament_mining.clustering import refined_disk, segment, metrics


def test_disk_preserves_dark_interior():
    a=np.zeros((64,64),np.uint8);a[8:56,8:56]=150;a[25:30,25:30]=10
    disk,_=refined_disk(a)
    assert disk[27,27] and not disk[0,0]


def test_kmeans_deterministic_alignment():
    a=np.full((40,40),150,np.uint8);a[10:20,10:20]=20
    disk=np.ones_like(a,bool)
    p,_=segment(a,disk,clusters=2)
    q,_=segment(a,disk,clusters=2)
    assert np.array_equal(p,q)
    assert p[10:20,10:20].all() and p.sum()==100
    assert a[0,0]==150


def test_metrics_full_frame():
    p=np.array([[True,True],[False,False]])
    t=np.array([[True,False],[True,False]])
    m=metrics(p,t)
    assert m['iou']==pytest.approx(1/3) and m['dice']==.5
    assert m['fn']==1


def test_invalid():
    with pytest.raises(ValueError): refined_disk(np.zeros((4,4),np.uint8))
    with pytest.raises(ValueError): segment(np.zeros((4,4),np.uint8),np.ones((4,4),bool))


@pytest.mark.parametrize('method', ['hierarchical','dbscan'])
def test_sampled_methods(method):
    from filament_mining.clustering import segment_sampled
    a=np.full((40,40),180,np.uint8);a[10:20,10:20]=20
    before=a.copy();disk=np.ones_like(a,bool)
    p,meta=segment_sampled(a,disk,method=method,clusters=2,fit_pixels=1000,min_samples=3)
    q,_=segment_sampled(a,disk,method=method,clusters=2,fit_pixels=1000,min_samples=3)
    assert np.array_equal(p,q) and np.array_equal(a,before)
    assert p.sum()==100 and meta['clusters_found']==2


def test_dbscan_all_noise():
    from filament_mining.clustering import segment_sampled
    a=np.arange(100,dtype=np.uint8).reshape(10,10)
    p,m=segment_sampled(a,np.ones_like(a,bool),method='dbscan',min_samples=101)
    assert not p.any() and m['clusters_found']==0 and m['noise_fraction']==1
