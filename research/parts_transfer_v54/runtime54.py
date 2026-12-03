"""Match a supplied single-part crop against a catalogue of labelled CAD views."""
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "v52_parts"
sys.path.insert(0, str(PARENT))
import runtime as prior


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, allow_nan=False, indent=2)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def shape(image):
    """Rotate the foreground's principal axis to horizontal. Keep holes and aspect ratio."""
    size = (192, 192)
    h, w = image.shape[:2]
    scale = min(size[0] / w, size[1] / h)
    rgb = cv2.resize(image, (max(1, round(scale*w)), max(1, round(scale*h))), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    border = np.concatenate((lab[0], lab[-1], lab[:,0], lab[:,-1]))
    spread = np.linalg.norm(border - np.median(border, axis=0), axis=1)
    distances = np.linalg.norm(lab - np.median(border, axis=0), axis=2).clip(0,255).astype(np.uint8)
    otsu, _ = cv2.threshold(distances, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    bw = (distances > max(8, min(40, otsu))).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    if n < 2:
        return np.zeros(264, dtype=np.float32)
    k = 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
    yy, xx = np.nonzero(labels == k)
    if len(yy) < 16:
        return np.zeros(264, dtype=np.float32)
    xy = np.column_stack((xx, yy)).astype(np.float64)
    xy -= xy.mean(axis=0)
    _, vectors = np.linalg.eigh(xy.T @ xy)
    uv = xy @ vectors[:, ::-1]
    uv -= uv.min(axis=0)
    extent = uv.max(axis=0) + 1
    dims = np.maximum(1, (extent * (64 / extent.max())).astype(int))
    cells = np.minimum((uv / extent * dims).astype(int), dims - 1)
    stamp = np.zeros((64,64), np.float32)
    dx, dy = (64-dims)//2
    stamp[cells[:,1]+dy, cells[:,0]+dx] = 1
    stamp = cv2.morphologyEx(stamp, cv2.MORPH_CLOSE, np.ones((3,3),np.uint8))
    small = cv2.resize(stamp,(16,16),interpolation=cv2.INTER_AREA)
    contours, tree = cv2.findContours((labels==k).astype(np.uint8),cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
    holes = [] if tree is None else [cv2.contourArea(c) for c, parent in zip(contours,tree[0,:,3]) if parent>=0 and cv2.contourArea(c)>8]
    hull = cv2.convexHull(np.column_stack((xx,yy)).astype(np.int32))
    proportions = [np.log(extent[0]/extent[1]) / 3, len(xy)/np.prod(extent),
                   len(xy)/max(1,cv2.contourArea(hull)), min(8,len(holes))/8,
                   min(1,sum(holes)/len(xy)), min(1,np.percentile(spread,90)/60),
                   min(1,len(xy)/max(1,bw.sum())), 1.]
    return np.r_[small.flatten(), proportions].astype(np.float32)


def extract(rows, extractor):
    encoded, shapes = [], []
    for start in range(0,len(rows),8):
        pixels = []
        for r in rows[start:start+8]:
            p = HERE.parent / r["root"] / r["path"]
            if digest(p) != r["sha256"]:
                raise ValueError("Source image checksum mismatch")
            with Image.open(p) as im:
                a = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
            pixels.append(prior.canvas(a))
            shapes.append(shape(a))
        encoded.append(extractor.features(torch.stack(pixels)))
    return torch.cat(encoded).cuda(), torch.from_numpy(np.asarray(shapes)).cuda()


@torch.no_grad()
def bank_features(metric, q, qshape, g, gshape, gallery):
    query = metric.encode(q, "photo")
    render = metric.encode(g, "render")
    cols = []
    qmask = qshape[:,:256].reshape(-1,16,16)
    for idx in gallery:
        refs = render[idx]
        mat = torch.einsum("qrd,vtd->qrvt", query, refs).amax(-1)
        legacy = mat.amax(-1).mean(1)
        per_view = mat.mean(1)
        vals,order = per_view.sort(dim=1,descending=True)
        refshape = gshape[idx]
        rmask = refshape[:,:256].reshape(-1,16,16)
        masks = [(qmask[:,None]-rmask[None].flip(dims)).abs().mean((-1,-2))
                 for dims in ((),(-1,),(-2,),(-1,-2))]
        match = torch.stack(masks).amin(0)
        scalars = (qshape[:,None,256:] - refshape[None,:,256:]).abs()
        best_shape = match.argmin(1)
        photo = torch.arange(len(query),device=q.device)
        best_view = order[:,0]
        summaries = [legacy, vals[:,0], vals[:,1], vals.mean(1), vals.std(1,unbiased=False),
                     match[photo,best_shape], match[photo,best_view], match.mean(1),
                     qshape[:,-1], qshape[:,-3], refshape[best_view,-1]]
        cols.append(torch.cat([torch.stack(summaries,1), scalars[photo,best_shape,:5], scalars[photo,best_view,:5]],1))
    return torch.stack(cols,1)


class Verifier(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.register_buffer("mean",torch.zeros(dim))
        self.register_buffer("scale",torch.ones(dim))
        self.net=nn.Sequential(nn.Linear(dim,32),nn.LayerNorm(32),nn.SiLU(),nn.Linear(32,1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self,x):
        correction = self.net(((x-self.mean)/self.scale).clamp(-5,5)).squeeze(-1)
        return x[...,0] + .22*correction.tanh()
