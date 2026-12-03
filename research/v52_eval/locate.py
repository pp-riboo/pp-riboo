"""Run the frozen research detector with one of the three verified OMR reference banks."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from protocol import HERE, MODEL, RESEARCH, read, digest


def locate(image_path, target):
    sys.path[:0]=[str(MODEL),str(RESEARCH/"proposals_v49_native")]
    import runtime52,runtime49
    runtime49.setup(5206)
    refs=read(RESEARCH/"v52_photos/cad.json")["models"][target]["references"]
    paths=[RESEARCH/asset["path"] for asset in refs]
    assert len(paths)==72 and all(digest(p)==r["sha256"] for p,r in zip(paths,refs))
    with Image.open(image_path) as image:
        rgb=np.array(ImageOps.exif_transpose(image).convert("RGB"))
    h,w=rgb.shape[:2]
    # Keep the input at the public evaluation's resolution and express output in
    # the displayed source photo's pixels after EXIF orientation correction.
    size=tuple(max(1,round(v*min(1.,640/max(h,w)))) for v in (w,h))
    photo=cv2.resize(rgb,size) if size!=(w,h) else rgb
    net=runtime52.Matcher52()
    net.bank(target,paths)
    detector=runtime49.old.load_selected()[0]
    gen=runtime49.ProposalGenerator(use_sam=True)
    with tempfile.TemporaryDirectory(prefix="local-proposals-",dir=HERE) as scratch, torch.inference_mode():
        shared=gen.generate.__globals__
        previous_directory=shared["HERE"]
        try:
            shared["HERE"]=Path(scratch)
            small=cv2.resize(photo,(256,256))
            prob=detector.probabilities(torch.from_numpy(small.copy()).permute(2,0,1)[None])[0]
            old=gen.generate(photo,prob,detector.proposals(small,prob,.5))
        finally:
            shared["HERE"]=previous_directory
        result=net.analyze(photo,old,prob,target)
    idx=result["index"]
    box=None if idx is None else (np.asarray(result["proposals"][idx]["box"])*[w/256,h/256,w/256,h/256]).round().astype(int).tolist()
    return dict(target=target, decision="retake" if idx is None else "region_accepted",
                box_xyxy=box, image_size=[w,h], score=max(result["scores"],default=None),
                gate=net.gate, scope="research target localization")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image",type=Path)
    parser.add_argument("--target",required=True,choices=["918","924","928"])
    args=parser.parse_args()
    print(json.dumps(locate(args.image,args.target)))
