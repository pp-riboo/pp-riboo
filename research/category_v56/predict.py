"""Local inference on a single image with no upload, saved copy, or capture logging."""
import argparse
from pathlib import Path
import torch
from score import Inference
from network import LABELS,read_image,route


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("photo",type=Path)
    args=parser.parse_args()
    target="cuda" if torch.cuda.is_available() else "cpu"
    with torch.inference_mode():
        p=Inference(target).predict([read_image(args.photo)])["v56"]
        print(dict(category=(LABELS+["retake"])[int(route(p)[0])],
                   scores={k:round(v,4) for k,v in zip(LABELS,p[0].tolist())}))
