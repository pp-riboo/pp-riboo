"""Offline single-image category check; reads only the specified photo and model."""
import argparse
from pathlib import Path

import torch
from router import LABELS, Encoders, load_head, predict_probs, read_image, route


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("photo",type=Path)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vectors,_,linear,tuned = Encoders(device).batch([read_image(args.photo)])
    p = predict_probs(load_head(device),vectors,linear,tuned)
    print(dict(category=(LABELS+["retake"])[int(route(p)[0])],
               scores={k:round(v,4) for k,v in zip(LABELS,p[0].tolist())}))


if __name__ == "__main__":
    main()
