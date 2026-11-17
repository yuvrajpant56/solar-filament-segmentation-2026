import json
from pathlib import Path
import numpy as np
import pytest
from PIL import Image
from filament_mining.data import decode_polygons,load_image,digest,Dataset
from filament_mining.preprocessing import extend_boundary,pipeline,features
from filament_mining.clustering import cluster,scores
from filament_mining.experiment import safe_directory,collect

CONFIG=dict(sigma=1.,clahe_clip=2.,clahe_tiles=4,blackhat_kernel=7,margin=0)


def sun():
    y,x=np.indices((96,120));disk=(x-60)**2+(y-48)**2<35**2
    image=np.zeros(disk.shape,np.uint8);image[disk]=150;image[43:48,45:70]=30
    return image,disk


def test_boundary_extension_preserves_interior_removes_black_edge():
    image,disk=sun();original=image.copy();extended=extend_boundary(image,disk)
    assert np.array_equal(extended[disk],image[disk])
    assert (extended[~disk]==150).all()
    assert np.array_equal(image,original)


def test_pipeline_native_shape_order_and_alignment():
    image,_=sun();before=image.copy();stages=pipeline(image,CONFIG)
    for name in ['extended','gaussian','clahe','response']:
        assert stages[name].shape==image.shape and stages[name].dtype==np.uint8
    assert np.array_equal(image,before)
    f=features(stages['response'],stages['domain'],.15)
    assert f.shape==(int(stages['domain'].sum()),3)
    y,x=np.nonzero(stages['domain'])
    assert np.allclose(f[:,1],.15*x/119) and np.allclose(f[:,2],.15*y/95)
    assert np.allclose(f[:,0],stages['response'][stages['domain']]/255)


def test_margin_explicit_not_free_evaluation():
    image,_=sun();a=pipeline(image,CONFIG);b=pipeline(image,{**CONFIG,'margin':8})
    assert b['domain'].sum()<a['domain'].sum()
    truth=a['domain'] & ~b['domain']
    assert scores(np.zeros_like(truth),truth)['fn']==int(truth.sum())


@pytest.mark.parametrize('changes',[{'sigma':0},{'blackhat_kernel':4},{'clahe_tiles':0},{'margin':-1}])
def test_bad_preprocessing(changes):
    with pytest.raises(ValueError):pipeline(sun()[0],{**CONFIG,**changes})


def test_invalid_and_constant():
    with pytest.raises(ValueError):pipeline(np.ones((96,120),np.uint8),CONFIG)
    with pytest.raises(ValueError):pipeline(np.ones((96,120),float),CONFIG)


@pytest.mark.parametrize('method',['kmeans','hierarchical','dbscan'])
@pytest.mark.parametrize('fit_pixels',[0,100])
def test_clustering_modes_deterministic(method,fit_pixels):
    x=np.zeros((200,3),np.float32);x[100:,0]=1
    c=dict(method=method,fit_pixels=fit_pixels,max_fit_pixels=300,clusters=2,eps=.1,min_samples=3)
    a,info=cluster(x,c,2026);b,_=cluster(x,c,2026)
    assert np.array_equal(a,b) and a[100:].all() and not a[:100].any()
    assert info['fit_mode']==('full' if fit_pixels==0 else 'sampled')


def test_resource_cap_no_silent_sampling():
    with pytest.raises(ValueError):cluster(np.zeros((100,3),np.float32),dict(method='hierarchical',fit_pixels=0,max_fit_pixels=50,clusters=2),1)


def test_dbscan_all_noise():
    x=np.random.default_rng(1).random((20,3),dtype=np.float32)
    p,info=cluster(x,dict(method='dbscan',fit_pixels=0,max_fit_pixels=100,eps=.001,min_samples=30),1)
    assert info['degenerate'] and not p.any()


def test_decode_xy_and_missing_file(tmp_path):
    m=decode_polygons([[3,1,7,1,7,3,3,3]],(5,10))
    assert m.shape==(5,10) and m[1:3,3:7].all() and m.sum()==8
    with pytest.raises(FileNotFoundError):load_image(tmp_path/'missing.jpeg')
    with pytest.raises(ValueError):decode_polygons([[0,0,100,0,1,1]],(5,10))


def test_image_loading(tmp_path):
    a=np.zeros((8,10),np.uint8);p=tmp_path/'test.jpeg';Image.fromarray(a).save(p)
    assert load_image(p,(8,10)).dtype==np.uint8
    with pytest.raises(ValueError):load_image(p)


def test_raw_output_guard(tmp_path):
    root=tmp_path/'data/raw/dataset';root.mkdir(parents=True)
    with pytest.raises(ValueError):safe_directory(root/'output',root)
    with pytest.raises(ValueError):safe_directory(root.parent,root)


def test_collect_incomplete_rejected(tmp_path):
    plan=dict(id='x',candidates=[dict(id='c',method='kmeans')],settings=dict(seeds=[1]))
    p=tmp_path/'plan.json';p.write_text(json.dumps(plan))
    with pytest.raises(ValueError):collect(p,tmp_path,tmp_path/'summary')


def test_full_2048_preprocessing_has_no_resampling():
    y,x=np.ogrid[:2048,:2048];disk=(x-1024)**2+(y-1024)**2<850**2
    a=np.zeros((2048,2048),np.uint8);a[disk]=150;a[1000:1008,800:1200]=30
    s=pipeline(a,{**CONFIG,'blackhat_kernel':31,'clahe_tiles':8})
    assert all(s[k].shape==(2048,2048) for k in ['extended','gaussian','clahe','response','domain'])
    assert s['domain'][1004,1000]
    assert np.array_equal(a[disk],s['extended'][disk])
