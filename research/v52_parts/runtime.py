"""Local, single-visible-part identification against a supplied catalog of CAD renders."""
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parent
CORPUS = ROOT.parent / "parts_v47"
PARENT = ROOT.parent / "parts_v47_train"
sys.path.insert(0, str(PARENT))
import common47 as parent
from common47 import np, cv2, torch, F, Image


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def catalog(role):
    exclusion = {"3022","3031","41682","99206"}
    rows = [dict(r, root="parts_v47") for r in read(CORPUS/"manifest.json") if r["split"]==role]
    extra = ROOT/f"additional-{role}.json"
    if extra.exists():
        rows.extend(dict(r, root=ROOT.name) for r in read(extra))
    if role=="train":
        rows = [r for r in rows if r["part_id"] not in exclusion]
    return rows


def isolated(rgb):
    """Estimate a loose single part's visible bounds on a mostly uniform background."""
    h,w = rgb.shape[:2]
    a = cv2.resize(rgb,(224,224))
    lab = cv2.cvtColor(a,cv2.COLOR_RGB2LAB).astype(np.float32)
    border = np.concatenate([lab[0],lab[-1],lab[:,0],lab[:,-1]])
    background = np.median(border,axis=0)
    delta = np.clip(np.linalg.norm(lab-background,axis=2),0,255).astype(np.uint8)
    cut,_ = cv2.threshold(delta,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    mask = (delta > max(9,min(cut,40))).astype(np.uint8)
    mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    n, cc, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n<2:
        return [0,0,w,h],False
    k = int(stats[1:,cv2.CC_STAT_AREA].argmax()+1)
    x,y,bw,bh,area = stats[k].tolist()
    if area<65 or area>224**2*.92:
        return [0,0,w,h],False
    return [int(x*w/224),int(y*h/224), min(w,int(np.ceil((x+bw)*w/224))),
            min(h,int(np.ceil((y+bh)*h/224)))],True


def canvas(rgb):
    box,usable = isolated(rgb)
    x,y,X,Y = box
    if usable and min(X-x,Y-y)>=3:
        rgb = rgb[y:Y,x:X]
    h,w = rgb.shape[:2]
    side=max(h,w)
    tw,th=max(1,round(192*w/side)),max(1,round(192*h/side))
    gray=cv2.cvtColor(cv2.resize(rgb,(tw,th)),cv2.COLOR_RGB2GRAY)
    a = np.full((224,224),238,np.uint8)
    y,x=(224-th)//2,(224-tw)//2
    a[y:y+th,x:x+tw]=gray
    return torch.from_numpy(a.copy())[None].expand(3,-1,-1)


class Extractor:
    def __init__(self):
        assert digest(PARENT/"model.pt")==read(PARENT/"frozen.json")["model_sha256"]
        self.backbone=parent.cnn46.MatchingCNN().cuda().eval().requires_grad_(False)
        self.backbone.load_state_dict(torch.load(PARENT/"model.pt",weights_only=True,map_location="cpu")["state"])

    @torch.inference_mode()
    def features(self, pixels):
        """Four rolls preserve handedness. All domains use the same fixed image extractor."""
        values = torch.cat([torch.rot90(pixels,k,(-2,-1)) for k in range(4)])
        encoded=[]
        m=self.backbone.backbone
        e=m.encoder
        for batch in values.split(12):
            batch=parent.norm(batch.cuda().float())
            x=e.maxpool(e.relu(e.bn1(e.conv1(batch))))
            x3=e.layer3(e.layer2(e.layer1(x)))
            x4=e.layer4(x3)
            encoded.append(torch.cat([F.normalize(F.adaptive_avg_pool2d(x3,2).flatten(1),dim=1),
                                      F.normalize(F.adaptive_avg_pool2d(x4,2).flatten(1),dim=1)],1).cpu())
        return torch.cat(encoded).view(4,len(pixels),-1).transpose(0,1).contiguous()


class IdentityMetric(torch.nn.Module):
    def __init__(self,dimension):
        super().__init__()
        self.trunk=torch.nn.Linear(dimension,128,bias=False)
        self.photo=torch.nn.Linear(128,128,bias=False)
        self.cad=torch.nn.Linear(128,128,bias=False)
        torch.nn.init.eye_(self.photo.weight)
        torch.nn.init.eye_(self.cad.weight)

    def encode(self, x, domain):
        z=self.trunk(x)
        z=z-z.mean(dim=-1,keepdim=True)
        return F.normalize((self.photo if domain=="photo" else self.cad)(z),dim=-1)


def features_for(records, extractor):
    features=[]
    for i in range(0,len(records),8):
        photos=[]
        for r in records[i:i+8]:
            path=ROOT.parent/r["root"]/r["path"]
            assert digest(path)==r["sha256"]
            with Image.open(path) as image:
                photos.append(canvas(np.asarray(image.convert("RGB"))))
        features.append(extractor.features(torch.stack(photos)))
    return torch.cat(features)


def lookup(metric, query, galleries):
    """Identity-level scores. Evidence from the best views of each part competes."""
    q = metric.encode(query,"photo")
    values=[]
    for refs in galleries:
        g=metric.encode(refs,"render").flatten(0,1)
        mat=q @ g.T
        values.append(mat.amax(-1).mean(-1))
    return torch.stack(values,dim=-1)


def policy(scores, gate):
    top = scores.topk(2,dim=-1)
    margin=top.values[...,0]-top.values[...,1]
    accepted=(margin>=gate["margin"]) & (top.values[...,0]>=gate["score"])
    return top.indices[...,0],accepted


def load_metric():
    lock=read(ROOT/"frozen.json")
    for name,sha in lock["files"].items():
        assert digest(ROOT/name)==sha
    ck=torch.load(ROOT/"model.pt",weights_only=True,map_location="cpu")
    model=IdentityMetric(ck["dimension"]).cuda().eval()
    model.load_state_dict(ck["state"])
    return model,lock["gate"]
