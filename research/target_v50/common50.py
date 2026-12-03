"""Local, proposal-aware query adaptation. Frozen reference and proposal branches."""
from pathlib import Path
import sys, importlib.util, json, hashlib, os
HERE=Path(__file__).resolve().parent;RESEARCH=HERE.parent
os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',WANDB_MODE='disabled',DO_NOT_TRACK='1')
sys.path.insert(0,str(RESEARCH/'proposals_v49_native'))
import common49 as oldcommon
from common49 import torch,np,cv2,Image,F,read,write,sha,setup,snap,tensor,prior,context_crop
import runtime49
SHARED=RESEARCH/'proposals_v49/proposals49.py'
EXPECTED_SHARED='0fc6ed4fafb7636ddabc506a7427678de48f08f3a8534aa151f176079889d3ed'
assert sha(SHARED)==EXPECTED_SHARED
spec=importlib.util.spec_from_file_location('v50_frozen_proposals',SHARED)
shared=importlib.util.module_from_spec(spec);spec.loader.exec_module(shared);shared.HERE=HERE
sys.path.insert(0,str(RESEARCH/'target_v48'))
from scenes48 import background_crop


def write(path,value):
    def convert(item):
        if isinstance(item,np.generic):return item.item()
        if isinstance(item,np.ndarray):return item.tolist()
        raise TypeError('Unsupported JSON value: '+type(item).__name__)
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(value,indent=2,default=convert,allow_nan=False),encoding='utf-8')


def query_parent():return oldcommon.load_context()


def lower(model,x):
    e=model.backbone.encoder;x=prior.norm(x.float())
    x=e.maxpool(e.relu(e.bn1(e.conv1(x))))
    return e.layer3(e.layer2(e.layer1(x)))


def upper(model,x):
    x=model.backbone.encoder.layer4(x.float());sp=model.backbone.spatial(x)
    raw=F.normalize(model.backbone.projector(torch.cat([x.mean((2,3)),F.adaptive_avg_pool2d(sp,(3,3)).flatten(1)],1)),dim=1)
    z=model.metric.query(raw);tokens=F.normalize(F.adaptive_avg_pool2d(sp,(4,4)).flatten(2).transpose(1,2),dim=2)
    return z,tokens


def bbox(mask):
    y,x=np.where(mask)
    return None if len(x)==0 else [int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)]


def native_pair(row):
    a=np.array(Image.open(RESEARCH/row['path']).convert('RGB'));m=np.array(Image.open(RESEARCH/row['mask']).convert('L'))>0
    return oldcommon.runtime_resolution(a,m,640)


def geom(proposals,prob):
    rows=[]
    for p in proposals:
        x1,y1,x2,y2=np.asarray(p['box'])/256;mask=p['mask'];area=max((x2-x1)*(y2-y1),1e-6)
        rows.append([float(mask.mean()),area,float(mask.mean())/area,(x2-x1)/(y2-y1+1e-6),
                     float(prob[mask].mean()),float(prob[mask].std()),
                     x2-x1,y2-y1,(x1+x2)/2,(y1+y2)/2])
    return torch.tensor(rows,dtype=torch.float32).reshape(-1,10)


def pair_features(z,tokens,bank,g):
    sims=z@bank['z'].T;top,idx=sims.topk(3,dim=1);rz=bank['z'][idx].mean(1)
    rt=bank['tokens'][idx[:,0]]
    local=torch.einsum('nqc,nrc->nqr',tokens,rt);qs,qi=local.max(2);rs,ri=local.max(1)
    xy=torch.stack(torch.meshgrid(torch.linspace(-1,1,4,device=z.device),torch.linspace(-1,1,4,device=z.device),indexing='ij'),-1).reshape(16,2)
    matched=xy[qi];delta=matched-xy;variance=((delta-delta.mean(1,keepdim=True))**2).sum(2).mean(1)
    relation=(torch.cdist(matched,matched)-torch.cdist(xy,xy)).abs().mean((1,2))
    cycle=(torch.gather(ri,1,qi)==torch.arange(16,device=z.device)[None]).float().mean(1)
    loc=torch.stack([qs.mean(1),qs.min(1).values,qs.std(1),rs.mean(1),rs.min(1).values,rs.std(1),local.diagonal(dim1=1,dim2=2).mean(1),cycle,variance,relation],1)
    return torch.cat([z*rz,(z-rz).abs(),top,loc,g],1).nan_to_num(0,posinf=0,neginf=0)


class QualityHead(torch.nn.Module):
    def __init__(self):
        super().__init__();self.layers=torch.nn.Sequential(torch.nn.Linear(535,128),torch.nn.SiLU(),torch.nn.Dropout(.1),torch.nn.Linear(128,32),torch.nn.SiLU(),torch.nn.Linear(32,1))
    def forward(self,x):return self.layers(x).squeeze(-1)


@torch.inference_mode()
def reference_bank(model,paths):
    arrays=[]
    for path in paths:
        a=np.array(Image.open(path).convert('RGB'));a,_=runtime49.old.crop(a,a.min(2)<225)
        arrays.extend([torch.rot90(tensor(a),k,(1,2)) for k in range(4)])
    zz=[];tt=[]
    for b in torch.stack(arrays).split(32):
        z,t=model.encode(b.cuda().float(),'reference',True);zz.append(z);tt.append(t)
    return dict(z=torch.cat(zz),tokens=torch.cat(tt))


def source_hashes():
    return {n:sha(HERE/n) for n in ['common50.py','scenes50.py','prepare50.py','train50.py','runtime50.py']}


def selected_index(scores,gate):
    if not len(scores):return None
    i=int(np.argmax(scores));return i if scores[i]>=gate else None
