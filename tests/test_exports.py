import json
import numpy as np
import pytest
from PIL import Image
from filament_mining.clustering import cluster
from filament_mining.preprocessing import pipeline
from filament_mining.exports import export_bundle


@pytest.mark.parametrize('method',['kmeans','hierarchical','dbscan'])
@pytest.mark.parametrize('count',[0,100])
def test_export_labels_do_not_change_predictions(method,count):
    x=np.zeros((200,3),np.float32);x[100:,0]=1
    c=dict(method=method,fit_pixels=count,max_fit_pixels=300,clusters=2,eps=.1,min_samples=3)
    binary,info=cluster(x,c,2026)
    exported,info2,labels=cluster(x,c,2026,return_labels=True)
    assert np.array_equal(binary,exported) and info==info2
    assert labels.shape==(200,) and labels.dtype==np.int32
    assert len(np.unique(labels))==2


def test_separate_exports_preserve_pixels_and_provenance(tmp_path):
    y,x=np.indices((96,120));disk=(x-60)**2+(y-48)**2<35**2
    image=np.zeros(disk.shape,np.uint8);image[disk]=150;image[43:48,45:70]=30
    config=dict(method='kmeans',preprocessing=dict(sigma=1.,clahe_clip=2.,clahe_tiles=4,blackhat_kernel=7,margin=0,variant='clahe'))
    stages=pipeline(image,config['preprocessing'])
    truth=np.zeros_like(disk);truth[43:48,45:70]=True
    pred=truth.copy();pred[45,46]=False;pred[50,50]=True
    labels=np.full(image.shape,-2,np.int32);labels[disk]=0;labels[pred]=1
    export_bundle(tmp_path,image,stages,pred,truth,labels,dict(config=config,image_id='one-record',seed=2026))
    assert np.array_equal(np.array(Image.open(tmp_path/'01_original.png')),image)
    assert np.array_equal(np.array(Image.open(tmp_path/'05_clustering_input_clahe.png')),stages['response'])
    assert not list(tmp_path.glob('*gaussian*.png'))
    assert np.array_equal(np.load(tmp_path/'cluster_labels.npz')['labels'],labels)
    error=np.array(Image.open(tmp_path/'12_error_map.png'))
    assert error[45,46].tolist()==[30,90,255] and error[50,50].tolist()==[230,40,40]
    metadata=json.loads((tmp_path/'properties.json').read_text())
    assert metadata['image_id']=='one-record' and metadata['metrics_for_this_record']['fp']==1
    assert metadata['dimensions']=={'height':96,'width':120}
    assert 'after_gaussian' not in '\n'.join(p.name for p in tmp_path.glob('*.png'))
