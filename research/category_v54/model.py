"""Three-way photo routing only. Product, step, and correctness remain unspecified."""
from pathlib import Path
import hashlib
import json

from PIL import Image, ImageOps
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import mobilenet_v3_small
from torchvision.transforms import functional as TF

HERE = Path(__file__).resolve().parent
R = HERE.parent
PROJECT = R.parent
LABELS = ["origami","lego","other"]
WEIGHTS = R/"torch-cache/checkpoints/mobilenet_v3_small-047dcff4.pth"
MEAN = (.485,.456,.406)
STD = (.229,.224,.225)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_image(path, crop=None):
    with Image.open(path) as raw:
        im = ImageOps.exif_transpose(raw).convert("RGB")
    return im.crop(crop) if crop else im


def resize(im):
    return ImageOps.pad(im, (192,192), method=Image.Resampling.BILINEAR, color=(128,128,128))


def tensor(im):
    return TF.normalize(TF.to_tensor(im),MEAN,STD)


class Router(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        backbone = mobilenet_v3_small(weights=None)
        if pretrained:
            backbone.load_state_dict(torch.load(WEIGHTS,weights_only=True,map_location="cpu"))
        self.features = backbone.features
        self.head = nn.Linear(576,len(LABELS))

    def encode(self, batch):
        return self.features(batch).mean((2,3))

    def forward(self, batch):
        return self.head(self.encode(batch))


def route(probabilities):
    best = probabilities.argmax(1)
    return torch.where(probabilities.max(1).values >= .70,best,torch.full_like(best,3))


def measures(truth, top, decisions):
    truth,top,decisions = (torch.as_tensor(v,dtype=torch.long).cpu() for v in (truth,top,decisions))
    rows = {}
    for i,name in enumerate(LABELS):
        group = truth==i
        rows[name] = dict(n=int(group.sum()),top_correct=int(((top==i)&group).sum()),
            accepted_correct=int(((decisions==i)&group).sum()),
            accepted_wrong=int(((decisions!=i)&(decisions!=3)&group).sum()),
            held=int(((decisions==3)&group).sum()),
            decisions=[int(((decisions==j)&group).sum()) for j in range(4)])
    total=len(truth)
    return dict(n=total,top_correct=int((truth==top).sum()),accepted_correct=int((truth==decisions).sum()),
                accepted_wrong=int(((truth!=decisions)&(decisions!=3)).sum()),held=int((decisions==3).sum()),
                macro_recall=sum(v["top_correct"]/v["n"] for v in rows.values() if v["n"])/sum(v["n"]>0 for v in rows.values()),
                by_class=rows)


def load_arm(name, device):
    lock = read(HERE/"frozen.json")
    path = HERE/(name+".pt")
    if digest(path) != lock["files"][path.name]:
        raise ValueError("Weight file differs from freeze record")
    model = Router().to(device)
    model.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
    return model.eval()


@torch.no_grad()
def legacy_bank(model):
    """Reproduce v40 visual branch, excluding the separate box-number OCR step."""
    area=R/"guide_v40"
    catalog=read(PROJECT/"unity/Assets/Yaneodo/Resources/catalog39.json")["items"]
    records=read(area/"records.json")["records"]
    features=[]
    for item in catalog:
        paths=[PROJECT/"unity/Assets/Yaneodo/Resources"/(item["cover"]+".png")]
        paths += [area/r["image"] for r in records if r["guide_id"]==item["id"] and r["split"]=="train" and r["kind"]=="normal"]
        vec=[]
        for i in range(0,len(paths),48):
            batch=torch.stack([tensor(read_image(p).resize((224,224),Image.Resampling.BICUBIC)) for p in paths[i:i+48]]).cuda()
            vec.append(F.normalize(model.encode(batch),dim=1))
        features.append((LABELS.index(item["category"]),torch.cat(vec)))
    return features


@torch.no_grad()
def legacy_predict(images, encoder, bank):
    batch=torch.stack([tensor(im.resize((224,224),Image.Resampling.BICUBIC)) for im in images]).cuda()
    q=F.normalize(encoder.encode(batch),dim=1)
    scores=torch.stack([(q @ refs.T).topk(min(3,len(refs)),dim=1).values.mean(1) for _,refs in bank],1)
    peak,best=scores.max(1)
    categories=torch.tensor([cat for cat,_ in bank],device=q.device)[best]
    return categories.cpu(),torch.where(peak>.75,categories,3).cpu()
