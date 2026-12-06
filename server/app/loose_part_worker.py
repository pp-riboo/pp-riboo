"""Rank an isolated 31146 piece against a locally installed TorchScript catalog."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
import torch


VERSION = "31146-loose-parts-1"


def input_views(image):
    rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    edges = np.concatenate((rgb[0],rgb[-1],rgb[:,0],rgb[:,-1]))
    contrast = np.linalg.norm(rgb.astype(np.float32)-np.median(edges,axis=0),axis=2)
    mask = (contrast > max(21,min(56,np.percentile(contrast,80)*.49))).astype("uint8")
    _,_,boxes,_ = cv2.connectedComponentsWithStats(cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8)))
    if len(boxes)<2:
        return None
    x,y,w,h,area=boxes[1+np.argmax(boxes[1:,4])]
    if area<=.02*mask.size or min(w,h)<=5:
        return None
    pad=max(3,round(max(w,h)*.055))
    region=rgb[max(0,y-pad):y+h+pad,max(0,x-pad):x+w+pad]
    gray=cv2.cvtColor(region,cv2.COLOR_RGB2GRAY)
    scale=152/max(gray.shape)
    h,w=np.maximum(1,np.rint(np.array(gray.shape)*scale).astype(int))
    tile=cv2.resize(gray,(w,h),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)
    frame=np.full((168,168),np.median(np.concatenate((tile[0],tile[-1],tile[:,0],tile[:,-1]))),np.uint8)
    y=(168-h)//2
    x=(168-w)//2
    frame[y:y+h,x:x+w]=tile
    return torch.from_numpy(np.stack((frame,np.rot90(frame))))


class Ranker:
    def __init__(self, folder):
        self.info=json.loads((folder/"catalog.json").read_text(encoding="utf8"))
        if self.info["version"]!=VERSION or len(set(self.info["catalog"]))!=87:
            raise ValueError("Unexpected part catalog")
        self.device="cuda" if torch.cuda.is_available() else "cpu"
        for filename in ("encoder.pt","readout.pt"):
            with (folder/filename).open("rb") as source:
                if hashlib.file_digest(source,"sha256").hexdigest()!=self.info["sha256"][filename]:
                    raise ValueError("Invalid local model bundle")
        self.encoder=torch.jit.load(str(folder/"encoder.pt"),map_location=self.device).eval()
        self.readout=torch.jit.load(str(folder/"readout.pt"),map_location=self.device).eval()

    @torch.inference_mode()
    def ranks(self, views):
        with torch.autocast(self.device,dtype=torch.float16,enabled=self.device=="cuda"):
            encoded=self.encoder(views.to(self.device))
        return self.readout(encoded.half().float())

    @torch.inference_mode()
    def predict(self, image):
        result=dict(model_version=VERSION,product_number="31146",source="model",scope="isolated_part",
                    status="uncertain",can_advance=False,candidate_ids=[],next_ids=[],alternative_ids=[],auto_show=False)
        views=input_views(image)
        if views is None:
            return result
        top,score,old,more=self.ranks(views)
        if not torch.isfinite(score):
            return result
        catalog=self.info["catalog"]
        best=[catalog[i] for i in top.tolist()]
        following=[catalog[i] for i in more.tolist() if catalog[i] not in best][:3]
        others=[catalog[i] for i in old.tolist() if catalog[i] not in best+following]
        if self.info.get("extra_ranking")=="primary-depth-v1":
            # Keep each photo's original number of suggestions and its first six ranks.
            others=[catalog[i] for i in more.tolist() if catalog[i] not in best+following][:len(others)]
        threshold=self.info["threshold"]
        result.update(status="candidates",candidate_ids=best,next_ids=following,alternative_ids=others,
                      auto_show=bool(self.info["auto_show"] and threshold is not None and score.item()>=threshold))
        return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["loose"])
    parser.add_argument("--image",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--key",choices=["31146"],required=True)
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[2]
    model=Ranker(Path(os.environ.get("RIBOO_31146_RANKER_DIR",root/"tmp/loose-ranker")))
    with Image.open(args.image) as photo:
        answer=model.predict(photo)
    args.output.write_text(json.dumps(answer,allow_nan=False),encoding="utf8")
