"""Run focused 31146 part recognition without a selected step, locally."""
import argparse
import json
from pathlib import Path
from PIL import Image
from truck_step_geometry import find_visible_parts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["parts"])
    parser.add_argument("--key", choices=["31146"], required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with Image.open(args.image) as image:
        visible = find_visible_parts(image)
    result = dict(source="model", model_version="truck-part-geometry", visible_parts=visible,
                  product_number=args.key, real_photo_validated=False, can_advance=False)
    args.output.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
