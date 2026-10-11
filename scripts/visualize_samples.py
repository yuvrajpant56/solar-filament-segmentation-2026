"""Deterministic sampling of physical training JPEGs; separate COCO record plots."""
import json
from filament_mining.dataset import load_image
from filament_mining.exploration import common_parser, inputs, sample_keys, safe_output
from filament_mining.visualization import plot_record, plot_areas
import matplotlib.pyplot as plt


def main():
    parser = common_parser(__doc__)
    parser.add_argument("--sample-size", type=int, default=3)
    args = parser.parse_args()
    safe_output(args.output,args.dataset_root)
    index, files = inputs(args)
    if index.issues:
        raise ValueError(index.issues)
    provenance = []
    for filename in sample_keys(index.by_filename,args.sample_size,args.seed):
        image = load_image(files[filename])
        # Deterministically select one record; never combine annotator groups.
        image_id = sorted(index.by_filename[filename])[0]
        fig = plot_record(image,index,image_id)
        target = args.output / f"sample_{len(provenance)+1:02d}.png"
        fig.savefig(target,dpi=140); plt.close(fig)
        provenance.append({"figure":target.name,"file_name":filename,"image_id":image_id,"all_record_ids_for_filename":index.by_filename[filename],"instances":[{"number":i+1,"annotation_id":a['id'],"category_id":a['category_id']} for i,a in enumerate(index.by_image[image_id])]})
    fig = plot_areas([a['area'] for a in index.annotations.values()])
    fig.savefig(args.output/'annotation_areas.png',dpi=140); plt.close(fig)
    (args.output/'provenance.json').write_text(json.dumps({"seed":args.seed,"selection":"sample physical filenames, then lexicographically first COCO record","samples":provenance},indent=2)+'\n')
    print(f"Saved {len(provenance)} sample figures and area distribution to {args.output}")


if __name__ == '__main__':
    main()
