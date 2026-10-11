import copy
import json
import numpy as np
import pytest
from pycocotools import mask as coco_mask
from filament_mining.annotations import AnnotationIndex, decode_segmentation


@pytest.fixture
def data():
    return {'images':[{'id':'a','file_name':'same.jpeg','height':8,'width':12},{'id':'b','file_name':'same.jpeg','height':8,'width':12}], 'categories':[{'id':1,'name':'Left'}], 'annotations':[{'id':'ann-a','image_id':'a','category_id':1,'area':6,'segmentation':[[2,1,5,1,5,3,2,3]]},{'id':'ann-b','image_id':'b','category_id':1,'area':6,'segmentation':[[6,4,9,4,9,6,6,6]]}]}


def test_mapping_and_provenance(data,tmp_path):
    path=tmp_path/'annotations.json'; path.write_text(json.dumps(data))
    index=AnnotationIndex.read(path)
    assert index.by_filename['same.jpeg']==['a','b']
    assert [a['id'] for a in index.by_image['a']]==['ann-a']
    assert [a['id'] for a in index.by_image['b']]==['ann-b']
    assert index.images['a']['file_name']=='same.jpeg'
    assert index.categories[1]['name']=='Left'
    assert not index.issues


def test_polygon_alignment(data):
    index=AnnotationIndex(data)
    mask=index.decode(index.annotations['ann-a'])
    expected=np.zeros((8,12),dtype=np.uint8); expected[1:3,2:5]=1
    np.testing.assert_array_equal(mask,expected)


@pytest.mark.parametrize('compressed',[False,True])
def test_rle_alignment(compressed):
    expected=np.zeros((4,5),dtype=np.uint8); expected[1:3,2]=1
    if compressed:
        rle=coco_mask.encode(np.asfortranarray(expected))
        rle['counts']=rle['counts'].decode('ascii')
    else:
        rle={'size':[4,5],'counts':[9,2,9]}
    np.testing.assert_array_equal(decode_segmentation(rle,4,5),expected)


@pytest.mark.parametrize('segmentation',[[[1,2,3]],[[0,0,99,0,2,3]],{'size':[2,2],'counts':[4]}, {'size':[8,12],'counts':[1]}])
def test_invalid_segmentation(segmentation):
    with pytest.raises(ValueError):
        decode_segmentation(segmentation,8,12)


def test_broken_references_reported(data):
    data['annotations'][0]['image_id']='missing'
    data['annotations'][1]['category_id']=99
    index=AnnotationIndex(data)
    assert len(index.issues)==2
    assert not index.by_image['a']


def test_duplicate_ids_rejected(data):
    data['images'].append(copy.deepcopy(data['images'][0]))
    with pytest.raises(ValueError,match='Duplicate images ID'):
        AnnotationIndex(data)


def test_duplicate_annotation_ids_rejected(data):
    data['annotations'].append(copy.deepcopy(data['annotations'][0]))
    with pytest.raises(ValueError,match='Duplicate annotations ID'):
        AnnotationIndex(data)


def test_malformed_metadata(data):
    del data['annotations'][0]['segmentation']
    data['annotations'][1]['area']=-1
    assert len(AnnotationIndex(data).issues)==2


def test_multiple_polygons_same_instance():
    mask=decode_segmentation([[1,1,3,1,3,3,1,3],[6,4,8,4,8,6,6,6]],8,12)
    expected=np.zeros((8,12),dtype=np.uint8)
    expected[1:3,1:3]=1; expected[4:6,6:8]=1
    np.testing.assert_array_equal(mask,expected)
