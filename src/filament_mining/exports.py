"""Lossless native-resolution image exports with numerical properties/provenance."""
import csv
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from .clustering import scores


def save_png(path, array):
    """Keep uint8 pixels unchanged; render binary masks as 0/255 for viewing."""
    if array.dtype==bool:
        array=array.astype(np.uint8)*255
    if array.dtype!=np.uint8:raise ValueError('PNG export expects uint8 or boolean')
    Image.fromarray(array).save(path,dpi=(300,300))


def properties(array, disk):
    result={'shape':list(array.shape),'dtype':str(array.dtype)}
    for label,values in [('full_frame',array.ravel()),('solar_disk',array[disk])]:
        result[label]=dict(min=int(values.min()),max=int(values.max()),mean=float(values.mean()),std=float(values.std()),
                           percentiles={str(p):float(np.percentile(values,p)) for p in (1,5,50,95,99)})
    return result


def outline(image,mask,color):
    rgb=np.repeat(image[...,None],3,axis=2)
    contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(rgb,contours,-1,color,2)
    return rgb


def export_bundle(output,image,stages,pred,truth,labels,metadata):
    """One physical image, one annotation record, one variant and method.

    Preprocessing arrays are unscaled. Histograms use all pixels inside the
    estimated solar disk. A separate response display uses explicitly recorded
    percentile stretching; it is never passed to clustering or evaluation.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=Path(output)
    if out.exists() and any(out.iterdir()):raise FileExistsError('Export directory must be empty')
    out.mkdir(parents=True,exist_ok=True)
    if pred.shape!=image.shape or truth.shape!=image.shape or labels.shape!=image.shape:
        raise ValueError('Export arrays must preserve native image alignment')
    variant=stages['variant'];method=metadata['config']['method']
    stages_to_save={'01_original':image,'02_boundary_extended':stages['extended']}
    if stages['gaussian'] is not None:
        stages_to_save['03_gaussian_after_boundary_extension']=stages['gaussian']
    if stages['clahe'] is not None:
        name=('04_clahe_after_gaussian_and_reextension' if variant=='combined' else
              '04_clahe_after_gaussian' if variant=='gaussian_clahe' else '04_clahe_only_after_boundary_extension')
        stages_to_save[name]=stages['clahe']
    stages_to_save[f'05_clustering_input_{variant}']=stages['response']
    stats={}
    fig,ax=plt.subplots(figsize=(7,4),constrained_layout=True)
    histogram_rows=[]
    for name,array in stages_to_save.items():
        save_png(out/f'{name}.png',array)
        stats[name]=properties(array,stages['disk'])
        counts=np.bincount(array[stages['disk']],minlength=256)
        ax.plot(np.arange(256),counts/counts.sum(),label=name,linewidth=1)
        histogram_rows.extend(dict(stage=name,intensity=i,pixel_count=int(c)) for i,c in enumerate(counts))
    ax.set(xlabel='Intensity / filter response (0–255)',ylabel='Fraction of solar-disk pixels',yscale='log')
    ax.legend(fontsize=6);fig.savefig(out/'intensity_histograms.png',dpi=300);plt.close(fig)
    with (out/'intensity_histograms.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['stage','intensity','pixel_count']);writer.writeheader();writer.writerows(histogram_rows)
    for name,array in [('06_solar_disk_mask',stages['disk']),('07_clustering_domain',stages['domain']),
                       (f'08_{method}_binary_prediction',pred),('09_ground_truth',truth)]:
        save_png(out/f'{name}.png',array)
    save_png(out/'10_annotation_overlay.png',outline(image,truth,(0,220,255)))
    save_png(out/f'11_{method}_prediction_overlay.png',outline(image,pred,(255,210,0)))
    error=np.zeros((*image.shape,3),np.uint8)
    error[pred&truth]=[30,200,60];error[pred&~truth]=[230,40,40];error[~pred&truth]=[30,90,255]
    save_png(out/'12_error_map.png',error)
    # Label -2 is outside the clustering domain; -1 is noise/unassigned.
    ids=np.unique(labels[labels>=0]);colored=np.zeros((*image.shape,3),np.uint8);colors={}
    cmap=plt.get_cmap('turbo')
    for i,label in enumerate(ids):
        color=(np.array(cmap((i+.5)/len(ids))[:3])*255).astype(np.uint8)
        colors[str(int(label))]=color.tolist();colored[labels==label]=color
    save_png(out/f'13_{method}_cluster_labels.png',colored)
    np.savez_compressed(out/'cluster_labels.npz',labels=labels.astype(np.int32))
    response=stages['response'];low,high=np.percentile(response[stages['disk']],[1,99])
    display=np.zeros_like(response) if high<=low else np.rint(np.clip((response.astype(float)-low)/(high-low),0,1)*255).astype(np.uint8)
    save_png(out/'14_response_display_only.png',display)
    data={**metadata,'variant':variant,'dimensions':{'height':image.shape[0],'width':image.shape[1]},
          'image_properties':stats,'disk_threshold':stages['threshold'],'disk_fraction':float(stages['disk'].mean()),
          'clustering_domain_fraction':float(stages['domain'].mean()),'metrics_for_this_record':scores(pred,truth),
          'excluded_annotated_pixels':int((truth&~stages['domain']).sum()),
          'error_colors':{'true_positive':[30,200,60],'false_positive':[230,40,40],'false_negative':[30,90,255]},
          'cluster_colors':colors,'cluster_label_conventions':{'outside_domain':-2,'noise_or_unassigned':-1},
          'display_only_stretch':{'input_low':float(low),'input_high':float(high),'percentiles':[1,99]},
          'png_convention':'Native-resolution lossless PNG; masks stored 0/255. Stage pixels are unchanged. Only file 14 is display-stretched.'}
    (out/'properties.json').write_text(json.dumps(data,indent=2)+'\n')
    (out/'README.txt').write_text('Each PNG is one separate image for this record and method.\n'
        'No plot axes or titles are embedded in native-resolution PNGs.\n'
        '05 is the actual clustering input; 14 is a display-only contrast stretch.\n'
        '09/10 use exactly the annotation record named in properties.json.\n'
        '12: green = true positive, red = false positive, blue = false negative, black = true negative.\n'
        '13 uses arbitrary cluster colors, not chirality classes. Labels and RGB colors are in properties.json.\n'
        'A degenerate fit has an empty prediction and unassigned labels, not successful background detection.\n'
        'Standalone CLAHE/black-hat files never imply Gaussian was used. Check variant and applied stage filenames.\n')
