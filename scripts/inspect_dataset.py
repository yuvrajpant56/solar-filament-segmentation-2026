"""Inspect COCO metadata and stream image/mask checks; never modify raw data."""
import json
from filament_mining.exploration import common_parser, inspect


def main():
    parser = common_parser(__doc__)
    parser.add_argument("--sample-size", type=int, default=5, help="Images per split; 0 checks all")
    parser.add_argument("--check-masks", action="store_true")
    parser.add_argument("--mask-records", type=int, default=3, help="COCO records to decode; 0 checks all")
    args = parser.parse_args()
    summary = inspect(args)
    print(json.dumps(summary, indent=2))
    return 1 if summary["issues"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
