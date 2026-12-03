"""Search the correct recorded stage within a known public PurelandFold design.

The photo may show any stage. CAD features use only the supplied guide's
folded faces. No query step, filename, error label or other video frame is an
inference input. The scalar progress model is the frozen project baseline.
"""
from pathlib import Path
import argparse
import hashlib
import json
import math

import cv2
import numpy as np
import torch
from torch import nn
from PIL import Image, ImageOps
from torchvision import models, transforms

OUT = Path(__file__).resolve().parent
RESEARCH = OUT.parent
PUBLIC = RESEARCH / "purelandfold"
OLD = RESEARCH / "results/progress-baseline"
PARENT = OLD / "research-progress-mobilenetv3.pt"
SEED = 5402
SIDE = 64
TEMPERATURE = .105
FEATURE_COUNT = 9


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def fitted_mask(mask):
    points = cv2.findNonZero(mask)
    if points is None:
        return np.zeros((SIDE, SIDE), np.uint8)
    x, y, w, h = cv2.boundingRect(points)
    ratio = (SIDE-4) / max(w, h)
    tw, th = max(1, round(w*ratio)), max(1, round(h*ratio))
    mini = cv2.resize(mask[y:y+h, x:x+w], (tw, th), interpolation=cv2.INTER_NEAREST)
    result = np.zeros((SIDE, SIDE), dtype=np.uint8)
    ix, iy = (SIDE-tw)//2, (SIDE-th)//2
    result[iy:iy+th, ix:ix+tw] = mini
    return result


def photo_shape(image):
    preview = image.copy()
    preview.thumbnail((360,360), Image.Resampling.LANCZOS)
    h, s, v = cv2.cvtColor(np.asarray(preview), cv2.COLOR_RGB2HSV).transpose(2,0,1)
    color = (s >= 84) & (v > 84)
    light = (s <= 75) & (v >= 148)
    skin = (h < 25) & (s > 32) & (s < 161) & (v > 95)
    rough = np.uint8((light | color) & ~skin)
    rough = cv2.morphologyEx(rough,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    n, labels, stats, centers = cv2.connectedComponentsWithStats(rough)
    if n < 2:
        return fitted_mask(rough), 0., 0.
    height, width = rough.shape
    center_distance = np.linalg.norm(centers[1:] / [width,height] - .5, axis=1)
    keep = 1 + np.argmax(stats[1:,cv2.CC_STAT_AREA] / (1 + 3*center_distance))
    mask = np.uint8(labels == keep)
    contour = max(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)
    cv2.drawContours(mask,[contour],0,1,-1)
    area = float(mask.mean())
    solidity = float(min(1, mask.sum() / max(1, cv2.contourArea(cv2.convexHull(contour)))))
    return fitted_mask(mask), area, solidity


def cad_stage(record):
    pattern = json.loads(record["cp.fold"])
    vertices = np.asarray(json.loads(record["flat_folder"])["Vf"],dtype="float64")
    faces = pattern["faces_vertices"]
    # One public step has inconsistent vertex counts. Keep its candidate in
    # the bank with no shape evidence and use progress-only for that candidate.
    if len(vertices) != len(pattern["vertices_coords"]) or not len(faces):
        return None
    if not np.isfinite(vertices).all() or any(i >= len(vertices) or i < 0 for f in faces for i in f):
        return None
    vertices -= vertices.mean(0)
    variants = []
    ref_area = 0.
    for angle in range(0,360,15):
        a = math.radians(angle)
        points = vertices @ [[math.cos(a),-math.sin(a)],[math.sin(a),math.cos(a)]]
        points -= points.min(0)
        # Fixed grid resolution in units of the public unfolded unit square.
        xy = np.round(points*112).astype(np.int32)+2
        lower = xy.max(0)+3
        if max(lower)>600:
            raise ValueError("Unexpected folded-paper extent")
        raster = np.zeros((lower[1],lower[0]),dtype=np.uint8)
        for face in faces:
            cv2.fillPoly(raster,[xy[face]],1)
        if angle == 0:
            ref_area = float(raster.sum()/112**2)
        normal = fitted_mask(raster)
        variants.extend((normal,np.fliplr(normal)))
    return np.array(variants,dtype=bool), ref_area, len(faces)


def observations(photo, bank):
    obs, area, solidity = photo_shape(photo)
    result = []
    for cad in bank:
        if cad is None or not np.any(obs):
            result.append([0.]*FEATURE_COUNT)
            continue
        masks, ref_area, nface = cad
        intersects = (masks & obs).sum((1,2))
        sums = masks.sum((1,2))
        ious = intersects / np.maximum(sums+obs.sum()-intersects,1)
        pick = int(ious.argmax())
        result.append([ious[pick], np.percentile(ious,80), intersects[pick]/obs.sum(),
                       intersects[pick]/max(1,sums[pick]), area, ref_area, solidity,
                       np.log1p(nface)/4., np.log((area+.002)/(ref_area+.002))])
    return torch.tensor(result,dtype=torch.float32)


class Progress:
    def __init__(self,device):
        ck=torch.load(PARENT,map_location="cpu",weights_only=True)
        self.device=device
        self.encoder=models.mobilenet_v3_small(weights=None)
        self.encoder.classifier=nn.Identity()
        self.encoder.load_state_dict(ck["backbone"])
        self.encoder.to(device).eval()
        self.head=nn.Sequential(nn.Linear(576,64),nn.ReLU(),nn.Dropout(.15),nn.Linear(64,1),nn.Sigmoid())
        self.head.load_state_dict(ck["head"]);self.head.to(device).eval()
        self.mu,self.sigma=ck["feature_mean"].to(device),ck["feature_std"].to(device)
        self.convert=transforms.Compose([transforms.ToTensor(),transforms.Normalize(
            (.485,.456,.406),(.229,.224,.225))])

    def prepare(self,im):
        return self.convert(ImageOps.pad(im.convert("RGB"),(224,224),color=(0,0,0)))

    @torch.no_grad()
    def encode(self,tensors):
        feat=torch.cat([self.encoder(x.to(self.device)) for x in tensors.split(32)])
        return feat.cpu(), self.head((feat-self.mu)/self.sigma).flatten().cpu()


class StageRanker(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean",torch.zeros(FEATURE_COUNT))
        self.register_buffer("std",torch.ones(FEATURE_COUNT))
        self.correction=nn.Sequential(nn.Linear(FEATURE_COUNT,24),nn.SiLU(),nn.Linear(24,1))

    def forward(self,shape,prior):
        logits=self.correction(((shape-self.mean)/self.std).clamp(-6,6)).squeeze(-1)
        return prior + 3 * torch.tanh(logits/3) * (shape[...,0]>0)


def records_for(metadata):
    result={}
    for r in metadata:
        result.setdefault(r["sequence"],[]).append(r)
    return {s:sorted(rows,key=lambda row:row["step"]) for s,rows in result.items()}


def load_queries(seqs,records,manifest,progress):
    observations_all=[];tensors=[];targets=[];relative=[];names=[]
    for s in seqs:
        rows=records[s]
        bank=[cad_stage(r) for r in rows]
        for pos,r in enumerate(rows):
            key=(s,r["step"])
            path=PUBLIC/"extracted"/s/f"{r['step']:02d}.jpg"
            if sha(path)!=manifest[key]["sha256"]:
                raise ValueError("Source photo hash changed")
            with Image.open(path) as raw:
                image=ImageOps.exif_transpose(raw).convert("RGB")
                tensors.append(progress.prepare(image))
                observations_all.append(observations(image,bank))
            names.append(s);targets.append(pos);relative.append(manifest[key]["progress"])
    features,estimates=progress.encode(torch.stack(tensors))
    return dict(shape=observations_all,targets=targets,relative=torch.tensor(relative),
                names=names,estimates=estimates,feature=features)


def crossfit_progress(data,device):
    # The historical regressor fitted the same 19 training designs. Obtain
    # independent noisy progress inputs for learning the residual by predicting
    # each training work with ridge trained only on the other designs.
    x,y=data["feature"].to(device),data["relative"].to(device)
    estimates=torch.empty_like(y)
    for name in sorted(set(data["names"])):
        held=torch.tensor([n==name for n in data["names"]],device=device)
        z=x[~held]; mean=z.mean(0);std=z.std(0).clamp_min(.05)
        z=(z-mean)/std
        center=y[~held].mean()
        gram=z@z.T+70*torch.eye(len(z),device=device)
        coeff=z.T@torch.linalg.solve(gram,y[~held]-center)
        estimates[held]=(((x[held]-mean)/std)@coeff+center).clamp(0,1)
    return estimates.cpu()


def pack(data,estimates,device):
    features=nn.utils.rnn.pad_sequence(data["shape"],batch_first=True)
    positions=[torch.linspace(0,1,len(s)) for s in data["shape"]]
    prior=nn.utils.rnn.pad_sequence([-abs(p-e)/TEMPERATURE for p,e in zip(positions,estimates)],
                                      batch_first=True,padding_value=-1e4)
    return features.to(device),prior.to(device),torch.tensor(data["targets"],device=device)


def summary(logits,targets):
    ranking=logits.argsort(dim=1,descending=True,stable=True)
    distance=(ranking[:,0]-targets).abs()
    return dict(n=len(targets),exact=int((distance==0).sum()),within_one=int((distance<=1).sum()),
                top_three=int((ranking[:,:3]==targets[:,None]).any(1).sum()),
                mean_absolute_stages=round(distance.float().mean().item(),4))


def measure(data,packed,ranker):
    x,p,y=packed
    with torch.no_grad():
        scores=ranker(x,p)
    report={"baseline_progress":summary(p,y),"trained_shape_plus_progress":summary(scores,y),"by_design":{}}
    for name in sorted(set(data["names"])):
        idx=torch.tensor([s==name for s in data["names"]],device=y.device)
        report["by_design"][name]={"baseline":summary(p[idx],y[idx]),"trained":summary(scores[idx],y[idx])}
    return report


def train():
    if any((OUT/n).exists() for n in ("frozen.json","model.pt","evaluation.json")):
        raise FileExistsError("Preserve existing experiment")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    device="cuda";torch.manual_seed(SEED);torch.set_num_threads(2)
    split=read(OLD/"split.json");groups=split["groups"]
    allgroups=sum(groups.values(),[])
    assert len(set(allgroups))==len(allgroups)==27
    manifest={(r["sequence"],r["step"]):r for r in split["records"]}
    assert all(len({r["split"] for r in manifest.values() if r["sha256"]==digest})==1
               for digest in {r["sha256"] for r in manifest.values()})
    records=records_for(read(PUBLIC/"metadata.json"))
    progress=Progress(device)
    fit=load_queries(groups["train"],records,manifest,progress)
    dev=load_queries(groups["val"],records,manifest,progress)
    fitpack=pack(fit,crossfit_progress(fit,device),device)
    devpack=pack(dev,dev["estimates"],device)
    x,p,y=fitpack
    model=StageRanker().to(device)
    flat=torch.cat(fit["shape"])
    model.mean.copy_(flat.mean(0));model.std.copy_(flat.std(0).clamp_min(.015))
    start=[v.detach().cpu().clone() for v in model.parameters()]
    optimizer=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.02)
    best=None;steps=0
    for epoch in range(1,33):
        for ix in torch.randperm(len(y),device=device).split(24):
            optimizer.zero_grad(set_to_none=True)
            loss=nn.functional.cross_entropy(model(x[ix],p[ix]),y[ix])
            loss.backward();optimizer.step();steps+=1
        with torch.no_grad():
            m=summary(model(devpack[0],devpack[1]),devpack[2])
        objective=(m["exact"],-m["mean_absolute_stages"])
        if best is None or objective>best:
            best=objective; selected=epoch
            best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best_state)
    torch.save(best_state,OUT/"model.pt")
    changed=sum(not torch.equal(a,b.detach().cpu()) for a,b in zip(start,model.parameters()))
    assert changed
    dump(OUT/"frozen.json",dict(seed=SEED,epochs=32,updates=steps,selected_epoch=selected,device="cuda",
         train_sequences=groups["train"],dev_sequences=groups["val"],train_images=len(y),
         dev_images=len(devpack[2]),trainable_parameters=sum(v.numel() for v in model.parameters()),
         changed_parameter_tensors=changed,parent_sha256=sha(PARENT),
         geometry_metadata_sha256=sha(PUBLIC/"metadata.json"),split_sha256=sha(OLD/"split.json"),
         model_sha256=sha(OUT/"model.pt"),code_sha256=sha(Path(__file__)),dev=measure(dev,devpack,model),
         historical_test_images_opened_by_training=False,app_applied=False))
    print("Frozen",steps,selected,flush=True)


def load_model(device):
    record=read(OUT/"frozen.json")
    for path,key in ((OUT/"model.pt","model_sha256"),(PARENT,"parent_sha256"),(PUBLIC/"metadata.json","geometry_metadata_sha256"),
                     (OLD/"split.json","split_sha256"),(Path(__file__),"code_sha256")):
        assert sha(path)==record[key]
    model=StageRanker().to(device)
    model.load_state_dict(torch.load(OUT/"model.pt",weights_only=True,map_location="cpu"))
    return model.eval()


def evaluate():
    if (OUT/"evaluation.json").exists():
        raise FileExistsError("This held-out comparison was completed")
    dev="cuda";model=load_model(dev);split=read(OLD/"split.json")
    records=records_for(read(PUBLIC/"metadata.json"))
    cases=load_queries(split["groups"]["test"],records,
        {(r["sequence"],r["step"]):r for r in split["records"]},Progress(dev))
    results=measure(cases,pack(cases,cases["estimates"],dev),model)
    dump(OUT/"evaluation.json",dict(scope="one frozen comparison on historical held-out designs, one video per design",
        source="CC BY 4.0 PurelandFold real normal demonstrations and published folded geometry",model_sha256=sha(OUT/"model.pt"),
        real_error_labels=0,app_applied=False,**results))
    print(results)


def predict(path,design):
    device="cuda" if torch.cuda.is_available() else "cpu"
    model=load_model(device); progress=Progress(device)
    bank=records_for(read(PUBLIC/"metadata.json"))[design]
    with Image.open(path) as raw:
        rgb=ImageOps.exif_transpose(raw).convert("RGB")
        _,est=progress.encode(progress.prepare(rgb)[None])
        obs=observations(rgb,[cad_stage(r) for r in bank]).to(device)
    prior=-abs(torch.linspace(0,1,len(bank))-est[0]).to(device)/TEMPERATURE
    with torch.no_grad():
        indices=model(obs,prior).argsort(descending=True,stable=True)[:3]
    return dict(design=design,candidate_steps=[bank[int(ix)]["step"] for ix in indices],
                scope="known PurelandFold guide",can_advance=False,error_diagnosis=None)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("command",choices=["train","evaluate","predict"])
    p.add_argument("--image",type=Path);p.add_argument("--design");args=p.parse_args()
    if args.command=="train":train()
    elif args.command=="evaluate":evaluate()
    elif args.image and args.design:print(json.dumps(predict(args.image,args.design)))
    else:p.error("predict requires --image and --design")
