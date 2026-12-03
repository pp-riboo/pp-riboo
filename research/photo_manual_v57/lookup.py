"""Local diagnostic: photographed visible part -> possible verified instruction pages."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
ROOT = RESEARCH.parent
sys.path[:0] = [str(RESEARCH/"parts_real_v57"), str(RESEARCH/"proposals_v49"), str(ROOT/"server")]
from infer import PartRecognizer
from proposals49 import ProposalGenerator, bbox, box_iou
from app.truck_manual_parts import lookup_manual_parts


def open_local(path):
    path=path.resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError("Choose a photograph inside the project")
    with Image.open(path) as source:
        return ImageOps.exif_transpose(source).convert("RGB")


def manual(design, product):
    if not design:
        return []
    if product == "31146":
        return lookup_manual_parts(design)
    index=json.loads((RESEARCH/"manual_real_v57/manual-index.json").read_text("utf-8"))
    return index["designs"].get(design,[])


def cut(image, box):
    if len(box)!=4 or not (0<=box[0]<box[2]<=1 and 0<=box[1]<box[3]<=1):
        raise ValueError("Expected left top right bottom, in fractions of the upright photograph")
    w,h=image.size
    return image.crop((int(box[0]*w),int(box[1]*h),int(np.ceil(box[2]*w)),int(np.ceil(box[3]*h))))


def proposals(photo, generator):
    rgb=np.asarray(photo)
    samples=[]
    # Frozen v49 settings. No manual IDs, product information or supplied boxes enter this call.
    for row in generator._infer_sam(rgb):
        mask=row["mask"]
        raw=np.asarray(bbox(mask,pad=.06))/np.array([mask.shape[1],mask.shape[0]]*2)
        box=raw.tolist()
        if any(box_iou(box,s[0])>.9 for s in samples):
            continue
        area=(raw[2]-raw[0])*(raw[3]-raw[1])
        if not .002<=area<=.72:
            continue
        # Ignore neighboring parts outside the proposed instance mask.
        foreground=cv2.resize(mask.astype("uint8"),photo.size,interpolation=cv2.INTER_NEAREST)>0
        isolated=Image.fromarray(np.where(foreground[...,None],rgb,np.uint8(190)))
        region=cut(isolated,box)
        if min(region.size)>=8:
            samples.append((box,region))
    return samples


def recognize_scene(photo, model, generator):
    samples=proposals(photo,generator)
    scores=model.predict_many([img for _,img in samples])
    return [dict(bbox=box,**s) for (box,_),s in zip(samples,scores)]


def load_recognizer(edition):
    if edition in ("loose","loose-candidate"):
        model=PartRecognizer()
        if edition=="loose-candidate":
            release=json.loads((RESEARCH/"assembled_part_model57/release.json").read_text("utf-8"))
            model.gate=release["baseline_candidate_gate"]
        return model
    sys.path.insert(0,str(RESEARCH/"assembled_part_model57"))
    from adapter import AssembledRecognizer
    return AssembledRecognizer(policy=edition.removeprefix("adapted-"))


def main():
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("image",type=Path)
    args.add_argument("--product",choices=["31146","microscope"],required=True)
    args.add_argument("--model",choices=["loose","loose-candidate","adapted-strict","adapted-candidate"],default="loose")
    group=args.add_mutually_exclusive_group(required=True)
    group.add_argument("--assembly",action="store_true")
    group.add_argument("--isolated",action="store_true")
    group.add_argument("--box",nargs=4,type=float,metavar=("LEFT","TOP","RIGHT","BOTTOM"))
    opt=args.parse_args()
    photo=open_local(opt.image)
    model=load_recognizer(opt.model)
    if opt.assembly:
        predictions=recognize_scene(photo,model,ProposalGenerator())
    else:
        box=opt.box or [0.,0.,1.,1.]
        predictions=[dict(bbox=box,**model.predict(cut(photo,box)))]
    links=[dict(design_id=p["observed_design"],bbox=p["bbox"],manual_candidates=refs)
           for p in predictions if (refs:=manual(p["observed_design"],opt.product))]
    print(json.dumps(dict(source="local_research_model",model=opt.model,product=opt.product,
                          comparison="design_shape_only",observed_color_checked=False,
                          matches=links,auto_advance=False),ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
