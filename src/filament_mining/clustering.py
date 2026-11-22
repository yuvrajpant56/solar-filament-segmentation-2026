"""Explicit full/sampled fits with chunked native-resolution assignment."""
import numpy as np
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.neighbors import NearestNeighbors


def cluster(features, config, seed, return_labels=False):
    if features.ndim!=2 or features.shape[1]!=3 or not np.isfinite(features).all():raise ValueError('Expected finite Nx3 features')
    count=config['fit_pixels'];method=config['method']
    if not isinstance(count,int) or count<0:raise ValueError('fit_pixels: 0=full, positive=explicit sample')
    n=len(features) if count==0 else min(count,len(features))
    if n<2:raise ValueError('Too few fitting pixels')
    # Mandatory safeguards, adjustable only through a deliberate configuration edit.
    if method in ('hierarchical','dbscan') and n>config['max_fit_pixels']:
        raise ValueError(f'{method}: {n} fit pixels exceeds declared resource cap; never silently sampling')
    ids=np.arange(len(features)) if count==0 else np.sort(np.random.default_rng(seed).choice(len(features),n,replace=False))
    sample=features[ids]
    if method in ('kmeans','hierarchical'):
        k=config['clusters']
        if not isinstance(k,int) or not 2<=k<=n:raise ValueError('Invalid cluster count')
        if method=='kmeans':
            model=KMeans(n_clusters=k,init='k-means++',n_init=10,max_iter=300,tol=1e-4,algorithm='lloyd',random_state=seed).fit(sample)
            labels=model.labels_;centers=model.cluster_centers_
        else:
            labels=AgglomerativeClustering(n_clusters=k,linkage='ward',metric='euclidean').fit_predict(sample)
            centers=np.array([sample[labels==i].mean(axis=0) for i in range(k)])
    elif method=='dbscan':
        model=DBSCAN(eps=config['eps'],min_samples=config['min_samples'],metric='euclidean',n_jobs=1).fit(sample)
        labels=model.labels_
    else:raise ValueError('Unknown method')
    unique=np.unique(labels[labels>=0]);info=dict(fit_pixels=n,total_pixels=len(features),fit_mode='full' if count==0 else 'sampled',clusters_found=len(unique),degenerate=len(unique)<2)
    if len(unique)<2:
        result=(np.zeros(len(features),bool),info)
        return (*result,np.full(len(features),-1,dtype=np.int32)) if return_labels else result
    # Dark filaments in intensity images; bright responses after black-hat.
    variant=config.get('preprocessing',{}).get('variant','combined')
    choose=max if variant in ('blackhat','combined') else min
    target=int(choose(unique,key=lambda i:float(sample[labels==i,0].mean())))
    if method=='hierarchical' and count==0:
        result=(labels==target,info)
        return (*result,labels.astype(np.int32)) if return_labels else result
    if method=='dbscan' and count==0:
        result=(labels==target,info)
        return (*result,labels.astype(np.int32)) if return_labels else result
    if method=='dbscan':
        core=model.core_sample_indices_;nn=NearestNeighbors(n_neighbors=1,algorithm='kd_tree').fit(sample[core])
    else:nn=NearestNeighbors(n_neighbors=1).fit(centers)
    pred=np.zeros(len(features),bool);noise=0
    all_labels=np.full(len(features),-1,dtype=np.int32) if return_labels else None
    for start in range(0,len(features),65536):
        d,near=nn.kneighbors(features[start:start+65536]);assigned=near[:,0]
        if method=='dbscan':
            assigned=np.where(d[:,0]<=config['eps'],labels[core[assigned]],-1);noise+=int((assigned<0).sum())
        pred[start:start+len(assigned)]=assigned==target
        if return_labels:all_labels[start:start+len(assigned)]=assigned
    info.update(noise_fraction=noise/len(features),target_cluster=target)
    return (pred,info,all_labels) if return_labels else (pred,info)


def scores(pred, truth):
    if pred.shape!=truth.shape or pred.dtype!=bool or truth.dtype!=bool:raise ValueError('Unaligned masks')
    tp=int((pred&truth).sum());fp=int((pred&~truth).sum());fn=int((~pred&truth).sum())
    return dict(tp=tp,fp=fp,fn=fn,iou=tp/(tp+fp+fn) if tp+fp+fn else 1.,dice=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 1.,precision=tp/(tp+fp) if tp+fp else 0.,recall=tp/(tp+fn) if tp+fn else 0.)
