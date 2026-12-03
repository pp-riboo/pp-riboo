"""Local-only utilities, no telemetry or user-identifying artifact fields."""
import os,sys,json,hashlib,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parent;R=ROOT.parent
sys.path.insert(0,str(R/'pose_v6/.deps'))
os.environ.update(HF_HUB_OFFLINE='1',WANDB_MODE='disabled',DO_NOT_TRACK='1')
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image,ImageOps
import cv2
from torchvision.models import resnet18
cv2.setNumThreads(1)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def dump(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def setup(seed=20261129):
 torch.set_num_threads(2);torch.manual_seed(seed);np.random.seed(seed);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
def norm(x):return (x/255-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
def snapshot(m):return {k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
def train_mode(m):
 m.train()
 for layer in m.modules():
  if isinstance(layer,torch.nn.BatchNorm2d):layer.eval()
def rgb(p,size=None):
 with Image.open(p) as im:
  im=ImageOps.exif_transpose(im).convert('RGB')
  if size:im=im.resize((size,size),Image.Resampling.BILINEAR)
  return np.array(im,copy=True)
def tensor(a):return torch.from_numpy(a.copy()).permute(2,0,1)
def fail(kind,value,tb):
 s=''.join(traceback.format_exception(kind,value,tb))
 for key in ['USERPROFILE','USERNAME','COMPUTERNAME']:
  v=os.environ.get(key)
  if v:s=s.replace(v,'<local>')
 sys.stderr.write(s.replace(str(R.parent),'<project>'))
sys.excepthook=fail

def main_component(mask):
 mask=(mask>.5).astype('uint8');count,labels,stats,_=cv2.connectedComponentsWithStats(mask,8)
 if count<2:return mask
 largest=1+stats[1:,cv2.CC_STAT_AREA].argmax();return (labels==largest).astype('uint8')

def object_crop(image,prob,size=224,margin=.10):
 mask=main_component(cv2.morphologyEx((prob>.5).astype('uint8'),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8)));ys,xs=np.where(mask>0);h,w=mask.shape
 if len(xs)<16:return cv2.resize(image,(size,size)),{'found':False,'bbox':[0.,0.,1.,1.],'area_fraction':float(mask.mean())}
 x1,x2=xs.min()/w,(xs.max()+1)/w;y1,y2=ys.min()/h,(ys.max()+1)/h;cx,cy=(x1+x2)/2,(y1+y2)/2;side=max((x2-x1)*image.shape[1],(y2-y1)*image.shape[0])*(1+2*margin);left=int(round(cx*image.shape[1]-side/2));top=int(round(cy*image.shape[0]-side/2));side=max(2,int(round(side)));canvas=np.full((side,side,3),128,np.uint8);sx1,sx2=max(left,0),min(left+side,image.shape[1]);sy1,sy2=max(top,0),min(top+side,image.shape[0]);canvas[sy1-top:sy2-top,sx1-left:sx2-left]=image[sy1:sy2,sx1:sx2]
 return cv2.resize(canvas,(size,size)),{'found':True,'bbox':[float(x1),float(y1),float(x2),float(y2)],'area_fraction':float(mask.mean())}

def angular(a,b):return np.degrees(np.arccos(np.clip(np.sum(a*b,axis=-1),-1,1)))
