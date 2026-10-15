"""Save a direct filament annotation overlay for one training JPEG."""
import argparse
import json
from pathlib import Path
from filament_mining.dataset import DEFAULT_ROOT, load_image
from filament_mining.exploration import inputs, safe_output
from filament_mining.visualization import plot_annotation_overlay
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--annotations', type=Path)
    parser.add_argument('--output', type=Path, default=Path('reports/single_annotation'))
    parser.add_argument('--filename', default='20120427063154Uh.jpeg')
    parser.add_argument('--image-id', help='Select a specific COCO record for this filename')
    args = parser.parse_args()
    index, files = inputs(args)
    if index.issues:
        raise ValueError(index.issues)
    if args.filename not in files or args.filename not in index.by_filename:
        parser.error('Filename must refer to an annotated training JPEG')
    ids = sorted(index.by_filename[args.filename])
    image_id = args.image_id or ids[0]
    if image_id not in ids:
        parser.error('--image-id does not belong to the selected filename')
    safe_output(args.output, args.dataset_root)
    target = args.output / 'annotation_overlay.png'
    provenance = args.output / 'provenance.json'
    if target.exists() or provenance.exists():
        parser.error('Output exists; choose a new --output directory')
    image = load_image(files[args.filename])
    fig = plot_annotation_overlay(image, index, image_id)
    fig.savefig(target, dpi=160)
    plt.close(fig)
    provenance.write_text(json.dumps({
        'file_name': args.filename, 'image_id': image_id,
        'available_record_ids': ids,
        'instances': [{'number': n, 'annotation_id': a['id'], 'category_id': a['category_id']}
                      for n,a in enumerate(index.by_image[image_id],1)]
    }, indent=2)+'\n')
    print(f'Saved {target} using COCO record {image_id}')


if __name__ == '__main__':
    main()
