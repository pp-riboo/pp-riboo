"""Project-local, offline research components; no user metadata or external tracking."""
import os
os.environ.update(HF_HUB_OFFLINE='1', WANDB_MODE='disabled', DO_NOT_TRACK='1')
import hashlib, json, sys, traceback
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision.models import resnet18
ROOT=Path(__file__).resolve().parent
R=ROOT.parent
SEED=20261128

def safe_error(kind,value,tb):
    msg=''.join(traceback.format_exception(kind,value,tb))
    for key in ['USERPROFILE','USERNAME','COMPUTERNAME']:
        value=os.environ.get(key)
        if value:msg=msg.replace(value,'<local>')
    sys.stderr.write(msg.replace(str(R.parent),'<project>'))
sys.excepthook=safe_error
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def dump(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def seed():torch.manual_seed(SEED);np.random.seed(SEED)
def setup():
    torch.set_num_threads(2);seed()
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
def begin(task,source):
    setup();assert torch.cuda.is_available()
    out=ROOT/'results'/task;out.mkdir(parents=True,exist_ok=True)
    if (out/'started.json').exists():raise RuntimeError('Existing run preserved. Create a separate experiment version.')
    dump(out/'started.json',{'cuda':True,'seed':SEED,'source_sha256':sha(source),'common_sha256':sha(Path(__file__)),'protocol_sha256':sha(ROOT/'protocol.json')})
    (out/'training-source-at-start.py').write_bytes(source.read_bytes());return out
def normalize(x):return (x/255.-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
def images(paths,size,pad=False):
    rows=[]
    for p in paths:
        with Image.open(p) as im:
            im=ImageOps.exif_transpose(im).convert('RGB')
            im=ImageOps.pad(im,(size,size)) if pad else im.resize((size,size),Image.Resampling.BILINEAR)
            rows.append(torch.from_numpy(np.array(im,copy=True)).permute(2,0,1))
    return torch.stack(rows)
def encoder(state=None):
    m=resnet18(weights=None)
    if state is not None:m.load_state_dict(state)
    m.fc=torch.nn.Identity();return m
def mode(model):
    model.train()
    for m in model.modules():
        if isinstance(m,torch.nn.BatchNorm2d):m.eval()
def snapshot(model):return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
def metrics(y,p):
    cm=torch.bincount(y.cpu().long()*21+p.cpu().long(),minlength=441).reshape(21,21)
    f=2*cm.diag().float()/(cm.sum(0)+cm.sum(1)).clamp_min(1)
    return {'accuracy':float((y.cpu()==p.cpu()).float().mean()),'macro_f1':float(f.mean())}
def binary(y,p):
    y=y.bool();p=p.bool();tp=int((y&p).sum());fn=int((y&~p).sum());fp=int((~y&p).sum());tn=int((~y&~p).sum())
    return {'missing':tp+fn,'hits':tp,'normal':tn+fp,'false_alarms':fp,'macro_f1':.5*(2*tp/max(1,2*tp+fn+fp)+2*tn/max(1,2*tn+fn+fp))}
def proof(initial,model):
    d=[float((v.cpu()-initial[k]).abs().max()) for k,v in model.state_dict().items() if v.is_floating_point()]
    return {'changed_encoder_tensors':sum(v>0 for v in d),'max_encoder_delta':max(d)}

class ReferenceMask(torch.nn.Module):
    def __init__(self,state=None):
        super().__init__();self.encoder=encoder(state)
        self.lateral=torch.nn.ModuleList([torch.nn.Conv2d(c*3,32,1) for c in [64,128,256,512]])
        self.decoder=torch.nn.Sequential(torch.nn.Conv2d(128,64,3,padding=1),torch.nn.ReLU(),torch.nn.Conv2d(64,1,1))
    def maps(self,x):
        m=self.encoder;x=m.maxpool(m.relu(m.bn1(m.conv1(x))))
        a=m.layer1(x);b=m.layer2(a);c=m.layer3(b);d=m.layer4(c);return [a,b,c,d]
    def forward(self,x,ref):
        a=self.maps(x);b=self.maps(ref)
        features=[F.interpolate(layer(torch.cat((u,v,(u-v).abs()),1)),size=a[0].shape[-2:],mode='bilinear',align_corners=False) for layer,u,v in zip(self.lateral,a,b)]
        return self.decoder(torch.cat(features,1))

class Representation(torch.nn.Module):
    def __init__(self,state=None):
        super().__init__();self.encoder=encoder(state)
        self.projector=torch.nn.Sequential(torch.nn.Linear(512,512),torch.nn.BatchNorm1d(512),torch.nn.ReLU(),torch.nn.Linear(512,256))
    def forward(self,x):return self.projector(self.encoder(x))
