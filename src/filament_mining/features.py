"""Small-grid spatial/texture clustering; predictions map back to native pixels."""
import cv2
import numpy as np
from sklearn.cluster import AgglomerativeClustering, DBSCAN
from sklearn.neighbors import NearestNeighbors
from .preprocessing import validate_image


def feature_maps(image, disk, size=512):
    """Return [intensity, black-hat, local darkness, local std, x, y].

    Analysis is on a square grid, with fixed 9-pixel texture windows. Texture
    channels use image-only 99th percentile scaling within the disk. Coordinates
    use [0,1]. Originals and annotations remain at native resolution.
    """
    validate_image(image)
    if not isinstance(size, int) or size < 16:
        raise ValueError('Analysis size must be an integer >=16')
    if disk.shape != image.shape or disk.dtype != bool or not disk.any():
        raise ValueError('Expected nonempty aligned boolean disk')
    small=cv2.resize(image,(size,size),interpolation=cv2.INTER_AREA)
    region=cv2.resize(disk.astype(np.uint8),(size,size),interpolation=cv2.INTER_NEAREST).astype(bool)
    if not region.any():
        raise ValueError('Disk disappeared at analysis resolution')
    intensity=small.astype(np.float32)/255
    mean=cv2.blur(intensity,(9,9))
    std=np.sqrt(np.maximum(cv2.blur(intensity**2,(9,9))-mean**2,0))
    darkness=np.maximum(mean-intensity,0)
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9))
    bh=cv2.morphologyEx(small,cv2.MORPH_BLACKHAT,kernel).astype(np.float32)/255
    channels=[intensity]
    for array in (bh,darkness,std):
        scale=float(np.percentile(array[region],99))
        channels.append(np.clip(array/max(scale,1e-6),0,1))
    yy,xx=np.indices(small.shape,dtype=np.float32)
    channels.extend([xx/(size-1),yy/(size-1)])
    return np.stack(channels,axis=-1),region


def predict_features(maps, region, native_disk, config, seed=2026, fit_pixels=2000):
    """Cluster sampled features, assign grid points, nearest-neighbor upsample.

    Target is selected using image-only darkness/black-hat, never ground truth.
    Ward extends clusters by nearest mean. DBSCAN uses nearest core within eps.
    Fewer than two clusters yields an explicit failure flag and an empty mask.
    """
    weights=np.asarray(config['weights'],dtype=np.float32)
    if weights.shape!=(6,) or not np.isfinite(weights).all() or (weights<0).any() or not weights.any():
        raise ValueError('Need six finite nonnegative weights, at least one positive')
    if maps.ndim!=3 or maps.shape[2]!=6 or region.shape!=maps.shape[:2] or region.dtype!=bool or not region.any() or not np.isfinite(maps).all():
        raise ValueError('Invalid feature maps/region')
    if native_disk.ndim!=2 or native_disk.dtype!=bool or not native_disk.any():
        raise ValueError('Invalid native disk')
    if fit_pixels<2:
        raise ValueError('At least two fitting pixels required')
    method=config['method']
    if method not in ('kmeans','hierarchical','dbscan'):
        raise ValueError('Unknown clustering method')
    raw=maps[region]
    features=raw*weights
    chosen=np.random.default_rng(seed).choice(len(features),min(fit_pixels,len(features)),replace=False)
    sample=np.ascontiguousarray(features[chosen],dtype=np.float32)
    k=config.get('clusters',3)
    if not isinstance(k,int) or k<2 or k>len(sample):
        raise ValueError('Invalid cluster count')
    if method=='kmeans':
        cv2.setRNGSeed(seed)
        _,labels,centers=cv2.kmeans(sample,k,None,(cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER,100,.001),5,cv2.KMEANS_PP_CENTERS)
        labels=labels.ravel()
    elif method=='hierarchical':
        labels=AgglomerativeClustering(n_clusters=k,linkage='ward').fit_predict(sample)
        centers=np.array([sample[labels==i].mean(axis=0) for i in range(k)])
    else:
        eps=config.get('eps',.08); minimum=config.get('min_samples',10)
        if not np.isfinite(eps) or eps<=0 or not isinstance(minimum,int) or minimum<1:
            raise ValueError('Invalid DBSCAN settings')
        model=DBSCAN(eps=eps,min_samples=minimum,n_jobs=1).fit(sample)
        labels=model.labels_
    ids=np.unique(labels[labels>=0])
    info={'clusters_found':len(ids),'fit_pixels':len(sample),'degenerate':len(ids)<2}
    if len(ids)<2:
        return np.zeros_like(native_disk),info
    rule=config.get('target','response')
    if rule not in ('dark','response'):
        raise ValueError('Unknown target rule')
    response=1-raw[chosen,0] if rule=='dark' else raw[chosen,1]+raw[chosen,2]
    target=int(max(ids,key=lambda label:float(response[labels==label].mean())))
    assigned=np.full(len(features),-1,dtype=int)
    if method=='dbscan':
        core=model.core_sample_indices_
        nn=NearestNeighbors(n_neighbors=1,algorithm='kd_tree',n_jobs=1).fit(sample[core])
    else:
        nn=NearestNeighbors(n_neighbors=1,algorithm='brute',n_jobs=1).fit(centers)
    for start in range(0,len(features),16384):
        distance,nearest=nn.kneighbors(features[start:start+16384])
        values=nearest[:,0] if method!='dbscan' else labels[core[nearest[:,0]]]
        if method=='dbscan': values=np.where(distance[:,0]<=eps,values,-1)
        assigned[start:start+len(values)]=values
    small=np.zeros(region.shape,np.uint8);small[region]=(assigned==target)
    native=cv2.resize(small,(native_disk.shape[1],native_disk.shape[0]),interpolation=cv2.INTER_NEAREST).astype(bool)&native_disk
    info.update(target_cluster=target,noise_fraction=float(np.mean(assigned<0)))
    return native,info


def candidate_configs():
    """Predeclared development search; baselines use the same analysis grid."""
    configs=[dict(name='intensity_baseline',method='kmeans',weights=[1,0,0,0,0,0],clusters=3,target='dark'),
             dict(name='response_baseline',method='kmeans',weights=[0,1,0,0,0,0],clusters=3,target='response')]
    for spatial in (0.,.15):
        weights=[.25,1,1,.5,spatial,spatial]
        for method in ('kmeans','hierarchical'):
            for k in (3,5):
                configs.append(dict(name=f'{method}_s{spatial}_k{k}',method=method,weights=weights,clusters=k,target='response'))
        for eps in (.08,.16):
            configs.append(dict(name=f'dbscan_s{spatial}_e{eps}',method='dbscan',weights=weights,eps=eps,min_samples=10,target='response'))
    return configs
