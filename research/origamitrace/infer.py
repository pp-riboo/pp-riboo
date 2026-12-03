"""Run the saved progress model on a user-specified photo; never approve folding."""
import argparse
import importlib.util
import json
from pathlib import Path
import torch
from PIL import Image

root = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    spec = importlib.util.spec_from_file_location("origamitrace_infer_predictor", root / "predict.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    predictor = module.Predictor(root / "results")
    with Image.open(args.image) as image:
        result = predictor.predict(image)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
