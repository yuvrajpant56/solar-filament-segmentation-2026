"""Render the actual preprocessing stages for a saved original image."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from filament_mining.preprocessing import pipeline

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
sample=ROOT/'runs/gaussian_clahe/evaluation/task_000/images/image_01'
metadata=json.loads((sample/'properties.json').read_text())
image=np.array(Image.open(sample/'01_original.png'))
config=json.loads((ROOT/'runs/course50_200/selection/frozen.json').read_text())['winners'][0]['preprocessing']
stages=pipeline(image,config)
# Only the black-hat display is stretched; scientific arrays remain unchanged.
high=max(1.,float(np.percentile(stages['response'][stages['disk']],99)))
panels=[('1. Original image',image,255),('2. Solar disk estimation',stages['disk'],1),
        ('3. Boundary extension',stages['extended'],255),('4. Gaussian smoothing',stages['gaussian'],255),
        ('5. CLAHE',stages['clahe'],255),('6. Black-hat filtering',stages['response'],high)]
fig,axes=plt.subplots(2,3,figsize=(6,4),facecolor='white')
for ax,(title,array,vmax) in zip(axes.flat,panels):
    ax.imshow(array,cmap='gray',vmin=0,vmax=vmax)
    ax.set_title(title,fontsize=7.5,pad=4);ax.axis('off')
fig.subplots_adjust(left=.02,right=.98,top=.94,bottom=.02,wspace=.07,hspace=.17)
fig.savefig(OUT/'preprocessing_pipeline.png',dpi=600,facecolor='white')
plt.close(fig)
(OUT/'preprocessing_pipeline_properties.json').write_text(json.dumps(dict(file_name=metadata['file_name'],config=config,blackhat_display_max=high,source=str(sample.relative_to(ROOT)),note='CLAHE panel includes the boundary re-extension used before black-hat in the implemented pipeline.'),indent=2)+'\n')
print(OUT/'preprocessing_pipeline.png')
