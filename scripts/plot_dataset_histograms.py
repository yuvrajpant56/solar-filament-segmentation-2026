"""Summarize every original training JPEG once, without preprocessing or annotation reuse."""
import argparse
import json
from pathlib import Path
import numpy as np
from filament_mining.dataset import DEFAULT_ROOT, index_images, load_image
from filament_mining.exploration import safe_output, write_csv
from filament_mining.visualization import plt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root',type=Path,default=DEFAULT_ROOT)
    parser.add_argument('--output',type=Path,default=Path('reports/dataset_histograms'))
    parser.add_argument('--figure-dir',type=Path,default=Path('Paper/Fig'))
    args=parser.parse_args()
    safe_output(args.output,args.dataset_root)
    safe_output(args.figure_dir,args.dataset_root)
    counts,rows,summary={},{},{}
    for split in ['train']:
        files=index_images(args.dataset_root/split/f'{split}_images')
        if not files:raise ValueError(f'No images in {split}')
        counts[split]=np.zeros(256,dtype=np.int64)
        rows[split]=[]
        for filename,path in files.items():
            image=load_image(path)
            counts[split]+=np.bincount(image.ravel(),minlength=256)
            rows[split].append({'split':split,'file_name':filename,'mean_intensity':float(image.mean())})
        histogram=counts[split]
        summary[split]={'images':len(files),'pixels':int(histogram.sum()),
                        'zero_pixel_percent':float(100*histogram[0]/histogram.sum()),
                        'mean_intensity':float(np.dot(np.arange(256),histogram)/histogram.sum()),
                        'image_mean_min':min(r['mean_intensity'] for r in rows[split]),
                        'image_mean_max':max(r['mean_intensity'] for r in rows[split])}
        print(f'Inspected {len(files)} {split} JPEGs',flush=True)
    plt.rcParams.update({'font.size':9})
    fig,axes=plt.subplots(1,2,figsize=(7.1,2.8),constrained_layout=True)
    all_means=[r["mean_intensity"] for split_rows in rows.values() for r in split_rows]
    mean_low=5*np.floor(min(all_means)/5)
    mean_high=5*np.ceil(max(all_means)/5)
    bins=np.arange(mean_low,mean_high+2,2)
    for split,color in [('train','#2369a1')]:
        label=f"{split.title()} ({summary[split]['images']} images)"
        axes[0].plot(np.arange(256),100*counts[split]/counts[split].sum(),color=color,label=label,linewidth=1.2)
        axes[1].hist([r['mean_intensity'] for r in rows[split]],bins=bins,histtype='step',linewidth=1.4,color=color,label=label)
    axes[0].set(xlabel='Pixel intensity',ylabel='Pixels (%) — logarithmic scale',yscale='log',xlim=(0,255),title='(a) Training pixel intensities')
    axes[1].set(xlabel='Mean image intensity',ylabel='Number of images',xlim=(mean_low,mean_high),title='(b) One mean per image')
    for ax in axes:
        ax.grid(axis='y',alpha=.2);ax.legend(fontsize=7,frameon=False)
    for ext in ['pdf','png']:fig.savefig(args.figure_dir/f'dataset_histograms.{ext}',dpi=220)
    plt.close(fig)
    write_csv(args.output/'pixel_histogram.csv',[{'intensity':i,'train_count':int(counts['train'][i])} for i in range(256)],['intensity','train_count'])
    write_csv(args.output/'image_means.csv',rows['train'],['split','file_name','mean_intensity'])
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
