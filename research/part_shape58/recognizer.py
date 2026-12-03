"""GPU part identifier preserving sidewalls in marked or proposed assembly regions."""
import copy
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
FOUNDATION = RESEARCH / "generalization_v10"
sys.path.insert(0, str(FOUNDATION / "vendor"))
from dinov2.hub.backbones import dinov2_vits14_reg

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

IDS = read(RESEARCH / "assembled_part_model57/release.json")["catalog"]
BRICKS = {"3001", "3002", "3003", "3004", "3008", "3009", "3010"}
PLATES = {"2445","3023","3832","4282","3034","3795","3020","4477","60479","3710",
          "3031","3021","3022","3032","3666","3460","3024","3623","3035","3036"}
SIDE = 168

def family(part):
    if part in BRICKS:
        return 0
    if part in PLATES:
        return 1
    return 2

def image_views(crop):
    """Keep all pixels and the aspect ratio; the sides can identify brick height."""
    img = crop.convert("RGB") if isinstance(crop, Image.Image) else Image.fromarray(crop).convert("RGB")
    w, h = img.size
    if min(w, h) < 2:
        raise ValueError("A visible part crop must be at least 2 pixels per side")
    scale = (SIDE - 12) / max(w,h)
    tile = img.resize((max(1, round(scale*w)), max(1, round(scale*h))), Image.Resampling.LANCZOS)
    pixels = np.asarray(tile)
    edges = np.concatenate((pixels[0], pixels[-1], pixels[:,0], pixels[:,-1]))
    color = tuple(np.median(edges, axis=0).astype(int))
    frame = Image.new("RGB",(SIDE,SIDE), color)
    frame.paste(tile, ((SIDE-tile.width)//2,(SIDE-tile.height)//2))
    mono = ImageOps.mirror(ImageOps.grayscale(frame)).convert("RGB")
    views = np.stack((np.asarray(frame), np.asarray(mono)))
    return torch.from_numpy(views).permute(0,3,1,2), float(np.clip(np.log(w/h),-3,3))

def foundation(device):
    file = FOUNDATION / "weights/dinov2_vits14_reg4_pretrain.pth"
    if digest(file) != read(FOUNDATION / "acquisition.json")["weights_sha256"]:
        raise ValueError("Unexpected foundation checkpoint")
    net = dinov2_vits14_reg(pretrained=False)
    net.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
    return net.to(device).requires_grad_(False).eval()

@torch.no_grad()
def prefix(model, batch):
    x = batch.float() / 255
    mean = x.new_tensor([.485,.456,.406])[None,:,None,None]
    std = x.new_tensor([.229,.224,.225])[None,:,None,None]
    x = model.prepare_tokens_with_masks((x-mean)/std)
    for block in model.blocks[:-1]:
        x = block(x)
    return x

class LowRankProjection(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.original = original
        self.down = nn.Linear(original.in_features, 8, bias=False)
        self.up = nn.Linear(8, original.out_features, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self,x):
        return self.original(x) + self.up(self.down(x))

class ShapeHead(nn.Module):
    def __init__(self, backbone, tune):
        super().__init__()
        self.block = copy.deepcopy(backbone.blocks[-1]).requires_grad_(False)
        self.norm = copy.deepcopy(backbone.norm).requires_grad_(False)
        if tune:
            self.block.attn.qkv = LowRankProjection(self.block.attn.qkv)
        self.project = nn.Sequential(nn.LayerNorm(384*4), nn.Linear(384*4,160), nn.GELU(),nn.Dropout(.16))
        self.part = nn.Linear(161,len(IDS)+1)
        self.shape = nn.Linear(161,3)

    def forward(self, tokens, ratio):
        z = self.norm(self.block(tokens.float()))
        grid = z[:,5:].reshape(-1,SIDE//14,SIDE//14,384)
        # Upper and lower interior bands keep local differences between studs and sidewalls.
        desc = torch.cat((z[:,0], grid[:,2:10,2:10].mean((1,2)), grid[:,2:6,2:10].mean((1,2)),
                          grid[:,6:10,2:10].mean((1,2))),dim=-1)
        hidden = torch.cat((self.project(desc), ratio[:,None]),dim=-1)
        return self.part(hidden), self.shape(hidden)

def evidence(part, shape):
    # The unknown design may itself be a brick or a plate; do not penalize unknown
    # just because the family is recognizable. Distribute the family prior over known IDs.
    f = shape.log_softmax(-1)
    families = torch.tensor([family(k) for k in IDS], device=part.device)
    bias = f[:,families] + np.log(3.)
    return torch.cat((part[:,:-1]+.35*bias,part[:,-1:]),dim=-1)

def decisions(logits, gate):
    scores, order = logits.softmax(-1).sort(dim=-1,descending=True)
    results = []
    for probability, idx in zip(scores.tolist(), order.tolist()):
        top = IDS[idx[0]] if idx[0] < len(IDS) else None
        margin = probability[0] - probability[1]
        observed = top if probability[0]>=gate["prob"] and margin>=gate["margin"] else None
        results.append(dict(top_design=top, observed_design=observed, probability=probability[0],
                            margin=margin, ranked=[IDS[i] if i < len(IDS) else None for i in idx[:3]]))
    return results

class ShapeRecognizer:
    def __init__(self,policy="candidate"):
        if policy not in ("candidate","strict"):
            raise ValueError("Unknown acceptance policy")
        self.ids = IDS
        lock = read(HERE/"release.json")
        weights = HERE/"model.pt"
        if digest(weights)!=lock["model_sha256"]:
            raise ValueError("Unexpected v58 part weights")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.backbone = foundation(self.device)
        self.head = ShapeHead(self.backbone,lock["tune"]).to(self.device)
        self.head.load_state_dict(torch.load(weights,map_location=self.device,weights_only=True))
        self.head.eval()
        self.gate = lock["strict_gate"] if policy=="strict" else lock["gate"]

    @torch.inference_mode()
    def predict_many(self, rgbs):
        result=[]
        for i in range(0,len(rgbs),8):
            views, ratios = zip(*(image_views(x) for x in rgbs[i:i+8]))
            ratio = torch.tensor(ratios,device=self.device).repeat_interleave(2)
            inp = torch.stack(views).flatten(0,1).to(self.device)
            part, shape = self.head(prefix(self.backbone,inp),ratio)
            logits = evidence(part,shape).reshape(-1,2,len(IDS)+1).mean(1)
            result.extend(decisions(logits,self.gate))
        return result

    def predict(self,rgb):
        return self.predict_many([rgb])[0]
