"""Whole-photo category routing, with optional reference regions only for training."""
from pathlib import Path
import json
import sys

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
R = HERE.parent
sys.path.insert(0, str(R / "category_v54"))
from model import LABELS, MEAN, STD, digest, load_arm, measures, read, read_image, resize, route


def write_json(path, value):
    with path.open("x", encoding="utf-8") as out:
        json.dump(value, out, ensure_ascii=False, indent=2, allow_nan=False)


def windows():
    boxes = [(0., 0., 1., 1.)]
    for size, grid in ((.60, 2), (.37, 3)):
        for y in np.linspace(0, 1-size, grid):
            for x in np.linspace(0, 1-size, grid):
                boxes.append((float(x), float(y), float(x+size), float(y+size)))
    return boxes


WINDOWS = windows()


def crop(im, box, margin=0.):
    x, y, right, bottom = box
    dx, dy = (right-x)*margin, (bottom-y)*margin
    left = min(im.width-1, max(0, int((x-dx)*im.width)))
    top = min(im.height-1, max(0, int((y-dy)*im.height)))
    end_x = min(im.width, max(left+1, round((right+dx)*im.width)))
    end_y = min(im.height, max(top+1, round((bottom+dy)*im.height)))
    return im.crop((left, top, end_x, end_y))


def region_weights(boxes):
    """Relative overlap with known objects; other objects may be unannotated."""
    area_scores = []
    for x, y, right, bottom in WINDOWS[1:]:
        best = 0.
        for x0, y0, x1, y1 in boxes:
            inter = max(0., min(right, x1)-max(x, x0)) * max(0., min(bottom, y1)-max(y, y0))
            box_area = (x1-x0)*(y1-y0)
            if inter / box_area >= .60:
                best = max(best, inter / ((right-x)*(bottom-y)+box_area-inter))
        area_scores.append(best)
    scores = torch.tensor(area_scores)
    return (scores >= .70*scores.max()) & (scores > 0.)


class Encoders:
    def __init__(self, device):
        self.device = torch.device(device)
        self.linear = load_arm("linear", self.device)
        self.tuned = load_arm("tuned", self.device)

    @torch.inference_mode()
    def batch(self, images, gold=None):
        all_views = []
        for im in images:
            all_views.extend([im, *(crop(im, w) for w in WINDOWS[1:])])
        extra_ids = []
        if gold is not None:
            for i, (im, box) in enumerate(zip(images, gold, strict=True)):
                if box:
                    all_views.append(crop(im, box, margin=.12))
                    extra_ids.append(i)
        batch = torch.from_numpy(np.stack([np.asarray(resize(im)) for im in all_views]))
        batch = batch.to(self.device).permute(0,3,1,2).float().div_(255.)
        batch = (batch-batch.new_tensor(MEAN)[None,:,None,None])/batch.new_tensor(STD)[None,:,None,None]
        features = torch.cat([self.linear.encode(part) for part in batch.split(96)])
        n = len(images)*len(WINDOWS)
        views = features[:n].reshape(len(images), len(WINDOWS), -1)
        gold_features = features.new_zeros(len(images), features.shape[1])
        if extra_ids:
            gold_features[extra_ids] = features[n:]
        linear = self.linear.head(views[:,0])
        tuned = self.tuned(batch[:n:len(WINDOWS)].contiguous())
        return views, gold_features, linear, tuned


class PairedRouter(nn.Module):
    def __init__(self):
        super().__init__()
        self.adapter = nn.Sequential(nn.Linear(576, 128), nn.LayerNorm(128), nn.GELU())
        self.local = nn.Linear(128, 1)
        self.scene = nn.Linear(128, 3)
        self.fuse = nn.Linear(2, 1)

    def adapt(self, x):
        return self.adapter(F.normalize(x, dim=-1) * (576**.5))

    def forward(self, features):
        adapted = self.adapt(features)
        local = self.local(adapted[:,1:]).squeeze(-1)
        scene = self.scene(adapted[:,0])
        strongest = local.topk(2, dim=1).values.mean(1)
        pooled = (local.softmax(1).unsqueeze(-1)*adapted[:,1:]).sum(1)
        lego = self.fuse(torch.stack((strongest, self.local(pooled).squeeze(1)),1))
        logits = scene + torch.cat((torch.zeros_like(lego), lego, torch.zeros_like(lego)),1)
        return logits, local, pooled


class WholeRouter(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(576,128),nn.LayerNorm(128),nn.GELU(),nn.Linear(128,3))

    def forward(self, features):
        return self.head(F.normalize(features[:,0],dim=-1)*(576**.5)), None, None


def predict_probs(head, features, linear, tuned):
    logits, _, _ = head(features)
    return .70*logits.softmax(1) + .15*linear.softmax(1) + .15*tuned.softmax(1)


def load_head(device, name="paired"):
    lock = read(HERE/"frozen.json")
    filename = {"paired":"paired.pt","whole":"whole.pt"}[name]
    if digest(HERE/filename) != lock["files"][filename]:
        raise ValueError("Mismatch in frozen head")
    head = (PairedRouter() if name=="paired" else WholeRouter()).to(device)
    head.load_state_dict(torch.load(HERE/filename, weights_only=True, map_location="cpu"))
    return head.eval()
