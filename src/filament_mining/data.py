"""Read-only native image loading and separate COCO-record masks."""
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
from pycocotools import mask as coco


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def load_image(path, shape=(2048,2048)):
    with Image.open(path) as im:
        if im.mode!='L' or im.format!='JPEG':raise ValueError(f'Not grayscale JPEG: {path}')
        image=np.array(im)
    if image.shape!=shape or image.dtype!=np.uint8:raise ValueError(f'Invalid shape/type: {path}')
    return image


class Dataset:
    def __init__(self, root):
        root=Path(root)
        path=root/'train/MAGFiLO_1.0_Annotations_kaggle2026_train.json'
        self.annotation_hash=hashlib.sha256(path.read_bytes()).hexdigest()
        data=json.loads(path.read_text())
        self.files={}
        for p in sorted((root/'train/train_images').rglob('*')):
            if p.suffix.lower() not in ('.jpg','.jpeg'):continue
            if p.name in self.files:raise ValueError(f'Duplicate physical filename: {p.name}')
            self.files[p.name]=p
        self.records={};self.by_filename={};self.annotations={};seen=set()
        categories={c['id'] for c in data['categories']}
        for r in data['images']:
            key=r['id']
            if key in self.records:raise ValueError('Duplicate image record ID')
            if r['file_name'] not in self.files:raise FileNotFoundError(r['file_name'])
            if (r['height'],r['width'])!=(2048,2048):raise ValueError('Unexpected record dimensions')
            self.records[key]=r;self.annotations[key]=[]
            self.by_filename.setdefault(r['file_name'],[]).append(key)
        for a in data['annotations']:
            if a['id'] in seen or a['image_id'] not in self.records or a['category_id'] not in categories:
                raise ValueError('Duplicate annotation or broken reference')
            seen.add(a['id']);self.annotations[a['image_id']].append(a)
        if not self.records:raise ValueError('Empty dataset')

    def truth(self, record_id):
        r=self.records[record_id];shape=(r['height'],r['width'])
        result=np.zeros(shape,bool)
        for a in self.annotations[record_id]:result |= decode_polygons(a['segmentation'],shape)
        return result


def decode_polygons(polygons, shape):
    """MAGFiLO polygon encoding; x/y coordinates, output indexed [y,x]."""
    if not isinstance(polygons,list) or not polygons:raise ValueError('Expected COCO polygons')
    h,w=shape
    for p in polygons:
        a=np.asarray(p,dtype=float)
        if a.ndim!=1 or len(a)<6 or len(a)%2 or not np.isfinite(a).all():raise ValueError('Invalid polygon')
        if (a[::2]<0).any() or (a[::2]>w).any() or (a[1::2]<0).any() or (a[1::2]>h).any():raise ValueError('Polygon outside image')
    mask=coco.decode(coco.merge(coco.frPyObjects(polygons,h,w)))
    if mask.shape!=shape:raise ValueError('Mask alignment error')
    return mask.astype(bool)
