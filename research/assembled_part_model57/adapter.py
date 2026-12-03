"""Load the locally trained real-assembly crop model."""
import hashlib
from pathlib import Path
import json
import sys
import torch
HERE=Path(__file__).resolve().parent
BASE=HERE.parent/"parts_real_v57"
sys.path.insert(0,str(BASE))
import infer as base

class AssembledRecognizer(base.PartRecognizer):
    def __init__(self,policy="candidate"):
        if policy not in ("candidate","strict"):
            raise ValueError("policy must be candidate or strict")
        lock=json.loads((HERE/"release.json").read_text("utf-8"))
        weights=HERE/"model.pt"
        if hashlib.sha256(weights.read_bytes()).hexdigest()!=lock["model_sha256"]:
            raise ValueError("Frozen assembly classifier checksum mismatch")
        self.ids=lock["catalog"]
        self.gate=lock["candidate_gate"] if policy=="candidate" else lock["strict_gate"]
        self.device="cuda" if torch.cuda.is_available() else "cpu"
        self.net=base.PartNet(len(self.ids)+1).to(self.device)
        self.net.load_state_dict(torch.load(weights,map_location=self.device,weights_only=True))
        self.net.eval()

def crop_box(image,coords,margin=0.):
    if len(coords)!=4 or not all(0<=v<=1 for v in coords):
        raise ValueError("Expected normalized xyxy coordinates")
    x,y,X,Y=coords
    w,h=image.size
    if X<=x or Y<=y:raise ValueError("Empty region")
    dx,dy=(X-x)*margin,(Y-y)*margin
    l,t=int(max(0,x-dx)*w),int(max(0,y-dy)*h)
    r,b=int(min(1,X+dx)*w+.9999),int(min(1,Y+dy)*h+.9999)
    if min(r-l,b-t)<4:raise ValueError("Part crop too small")
    return image.crop((l,t,r,b))
