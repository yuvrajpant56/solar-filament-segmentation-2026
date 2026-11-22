"""Boundary extension -> Gaussian -> CLAHE -> black-hat, at native size."""
import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt


def validate(image):
    if not isinstance(image,np.ndarray) or image.ndim!=2 or not image.size or image.dtype!=np.uint8:
        raise ValueError('Expected nonempty 2D uint8 image')


def disk_mask(image):
    """Otsu threshold, largest external contour filled; no annotation input."""
    validate(image)
    if image.min()==image.max():raise ValueError('Cannot find solar disk in constant image')
    threshold,binary=cv2.threshold(image,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    contours,_=cv2.findContours(binary,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    mask=np.zeros_like(image)
    cv2.drawContours(mask,[max(contours,key=cv2.contourArea)],-1,1,cv2.FILLED)
    disk=mask.astype(bool)
    if not .2<float(disk.mean())<.95:raise ValueError('Implausible disk area; inspect image')
    return disk, float(threshold)


def extend_boundary(image, disk):
    """Replace outside values with nearest in-disk intensity; do not shrink disk.

    Removes the artificial black-background discontinuity seen by local filters.
    It does not correct natural solar limb darkening or guarantee no edge artifact.
    """
    validate(image)
    if disk.shape!=image.shape or disk.dtype!=bool or not disk.any():raise ValueError('Invalid disk mask')
    indices=distance_transform_edt(~disk,return_distances=False,return_indices=True)
    return image[tuple(indices)].copy()


def pipeline(image, config):
    validate(image)
    sigma=config['sigma'];clip=config['clahe_clip'];tiles=config['clahe_tiles'];kernel=config['blackhat_kernel'];margin=config['margin']
    if not np.isfinite(sigma) or sigma<=0 or not np.isfinite(clip) or clip<=0:raise ValueError('Invalid sigma/clip')
    if not isinstance(tiles,int) or not 1<=tiles<=min(image.shape):raise ValueError('Invalid CLAHE tiles')
    if not isinstance(kernel,int) or kernel<3 or kernel%2==0 or kernel>min(image.shape):raise ValueError('Invalid black-hat kernel')
    if not isinstance(margin,int) or margin<0:raise ValueError('Invalid boundary margin')
    disk,threshold=disk_mask(image)
    extended=extend_boundary(image,disk)
    variant=config.get('variant','combined')
    if variant not in ('original','gaussian','clahe','blackhat','gaussian_clahe','combined'):
        raise ValueError('Unknown preprocessing variant')
    gaussian=clahe=None
    if variant=='original':
        response=image.copy()
    elif variant=='gaussian':
        gaussian=cv2.GaussianBlur(extended,(0,0),sigmaX=sigma)
        response=gaussian
    elif variant=='gaussian_clahe':
        gaussian=cv2.GaussianBlur(extended,(0,0),sigmaX=sigma)
        clahe=cv2.createCLAHE(clipLimit=clip,tileGridSize=(tiles,tiles)).apply(gaussian)
        response=clahe
    elif variant=='clahe':
        clahe=cv2.createCLAHE(clipLimit=clip,tileGridSize=(tiles,tiles)).apply(extended)
        response=clahe
    else:
        source=extended
        if variant=='combined':
            gaussian=cv2.GaussianBlur(extended,(0,0),sigmaX=sigma)
            clahe=cv2.createCLAHE(clipLimit=clip,tileGridSize=(tiles,tiles)).apply(gaussian)
            clahe=extend_boundary(clahe,disk)
            source=clahe
        element=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(kernel,kernel))
        response=cv2.morphologyEx(source,cv2.MORPH_BLACKHAT,element)
    domain=disk & (distance_transform_edt(disk)>margin) if margin else disk.copy()
    if not domain.any():raise ValueError('Boundary margin removes entire disk')
    return dict(variant=variant,extended=extended,gaussian=gaussian,clahe=clahe,response=response,disk=disk,domain=domain,threshold=threshold)


def features(response, domain, spatial_weight):
    """Exactly [processed intensity/255, weight*x/(W-1), weight*y/(H-1)]."""
    validate(response)
    if domain.shape!=response.shape or domain.dtype!=bool or not domain.any():raise ValueError('Invalid domain')
    if not np.isfinite(spatial_weight) or spatial_weight<0:raise ValueError('Invalid spatial weight')
    y,x=np.nonzero(domain);h,w=response.shape
    return np.column_stack((response[domain]/255.,spatial_weight*x/max(w-1,1),spatial_weight*y/max(h-1,1))).astype(np.float32)
