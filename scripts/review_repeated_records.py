"""Compare annotation counts across records without matching or merging instances."""
import json
from filament_mining.exploration import common_parser, inputs, safe_output


def main():
    parser = common_parser(__doc__)
    args = parser.parse_args()
    safe_output(args.output, args.dataset_root)
    index, _ = inputs(args)
    if index.issues:
        raise ValueError(index.issues)
    records = []
    for filename, ids in sorted(index.by_filename.items()):
        if len(ids) > 1:
            counts = {key: len(index.by_image[key]) for key in ids}
            records.append({
                "file_name": filename,
                "record_annotation_counts": counts,
                "different_counts": len(set(counts.values())) > 1,
            })
    summary = {
        "repeated_filenames": len(records),
        "filenames_with_differing_annotation_counts": sum(r["different_counts"] for r in records),
        "note": "Count differences do not establish instance correspondence or quantify mask agreement.",
        "records": records,
    }
    (args.output / "repeated_record_review.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Reviewed {len(records)} repeated filenames")


if __name__ == "__main__":
    main()
