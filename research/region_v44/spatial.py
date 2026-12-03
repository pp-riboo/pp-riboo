"""Whole-silhouette and local spatial relation candidate scoring.

Local cells are visual regions, not identified LEGO part instances.
The v43 foreground and feature encoder remain frozen.
"""
import sys
from pathlib import Path
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/'region_v43'))
from metric_regions import *
from utils20 import norm

def crop(image,mask):
 ys,xs=np.where(mask)
 if not len(xs):return np.full((224,224,3),238,np.uint8),np.zeros((224,224),np.uint8)
 side=max(2,int(round(max(xs.max()+1-xs.min(),ys.max()+1-ys.min())*1.2)));x=int(round((xs.min()+xs.max()+1-side)/2));y=int(round((ys.min()+ys.max()+1-side)/2));h,w=mask.shape
 a=np.full((side,side,3),238,np.uint8);m=np.zeros((side,side),np.uint8);sx,sy=max(0,x),max(0,y);ex,ey=min(w,x+side),min(h,y+side)
 a[sy-y:ey-y,sx-x:ex-x]=np.where(mask[sy:ey,sx:ex,None],image[sy:ey,sx:ex],238);m[sy-y:ey-y,sx-x:ex-x]=mask[sy:ey,sx:ex]
 return cv2.resize(a,(224,224)),cv2.resize(m,(224,224),interpolation=cv2.INTER_NEAREST)

class SpatialRegions(MetricRegions):
 def __init__(self,load_head=False):
  super().__init__();self.reference_descriptors={};self.head=None
  if load_head:
   ck=torch.load(OUT/'scorer.pt',weights_only=True,map_location='cpu');self.head=Scorer(ck['dimension']).cuda().eval();self.head.load_state_dict(ck['state'])
 @torch.inference_mode()
 def describe(self,images,masks,reference=False):
  output={k:[] for k in ['global','raw','tokens','mask','weight']}
  for start in range(0,len(images),24):
   x=images[start:start+24].cuda().float();mask=masks[start:start+24].cuda().float();e=self.ranker.encoder;z=norm(x);z=e.maxpool(e.relu(e.bn1(e.conv1(z))));z=e.layer4(e.layer3(e.layer2(e.layer1(z))));sp=self.ranker.spatial(z);raw=F.normalize(self.ranker.projector(torch.cat([z.mean((2,3)),F.adaptive_avg_pool2d(sp,(3,3)).flatten(1)],1)),dim=1)
   output['raw'].append(raw);output['global'].append(self.metric.reference(raw) if reference else self.metric.query(raw));output['tokens'].append(F.normalize(F.adaptive_avg_pool2d(sp,(4,4)).flatten(2).transpose(1,2),dim=2));output['mask'].append(F.adaptive_avg_pool2d(mask[:,None],(8,8)).flatten(1));output['weight'].append(F.adaptive_avg_pool2d(mask[:,None],(4,4)).flatten(1))
  return {k:torch.cat(v) for k,v in output.items()}
 @torch.inference_mode()
 def bank(self,key,paths):
  if key not in self.reference_descriptors:
   pairs=[]
   for p in paths:
    a=np.array(Image.open(p).convert('RGB'));pairs.append(crop(a,a.min(2)<225))
   self.reference_descriptors[key]=self.describe(torch.stack([tensor(a) for a,m in pairs]),torch.stack([torch.from_numpy(m.copy()) for a,m in pairs]),True)
  return self.reference_descriptors[key]
 @torch.inference_mode()
 def proposals(self,image,prob,threshold=.5):
  binary=cv2.morphologyEx((prob>threshold).astype('uint8'),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8));count,labels,stats,_=cv2.connectedComponentsWithStats(binary,8);ids=sorted(range(1,count),key=lambda k:-stats[k,cv2.CC_STAT_AREA])[:20];rows=[]
  for k in ids:
   if stats[k,cv2.CC_STAT_AREA]<8:continue
   mask=labels==k;rows.append(dict(mask=mask,box=box_from_mask(mask),mean_probability=float(prob[mask].mean())))
  return self.add_descriptors(image,rows)
 @torch.inference_mode()
 def add_descriptors(self,image,rows):
  if not rows:return rows
  pairs=[crop(image,r['mask']) for r in rows];desc=self.describe(torch.stack([tensor(a) for a,m in pairs]),torch.stack([torch.from_numpy(m.copy()) for a,m in pairs]))
  for i,row in enumerate(rows):row['descriptor']={k:v[i] for k,v in desc.items()}
  return rows
 @torch.inference_mode()
 def choose(self,proposals,bank,gate):
  if not proposals:return None
  features=torch.stack([pair_features(r['descriptor'],bank) for r in proposals]);scores=self.head(features).sigmoid();scores=torch.where(torch.isfinite(scores),scores,torch.full_like(scores,-1));i=int(scores.argmax())
  if float(scores[i])<gate:return None
  return dict(proposals[i],cad_score=float(scores[i]))

@torch.inference_mode()
def pair_features(q,r):
 """Per-view whole silhouette and bidirectional local relationship features."""
 qm=q['mask'][None];rm=r['mask'];qw=q['weight'];rw=r['weight'];eps=1e-6
 sim=torch.einsum('qc,vrc->vqr',q['tokens'],r['tokens']);validr=rw>.1;validq=qw>.1
 qs,qi=sim.masked_fill(~validr[:,None,:],-2).max(2);rs,ri=sim.masked_fill(~validq[None,:,None],-2).max(1)
 wq=qw/(qw.sum()+eps);wr=rw/(rw.sum(1,keepdim=True)+eps)
 coord=torch.stack(torch.meshgrid(torch.linspace(-1,1,4,device=sim.device),torch.linspace(-1,1,4,device=sim.device),indexing='ij'),-1).reshape(16,2)
 matched=coord[qi];delta=matched-coord[None];mean=(delta*wq[None,:,None]).sum(1);variance=((delta-mean[:,None]).square().sum(2)*wq).sum(1)
 distance=torch.cdist(coord,coord);matched_distance=torch.cdist(matched,matched);relation=((matched_distance-distance).abs()*(wq[:,None]*wq[None,:])[None]).sum((1,2))
 cycle=(torch.gather(ri,1,qi)==torch.arange(16,device=sim.device)[None]).float();diagonal=sim.diagonal(dim1=1,dim2=2)
 intersection=torch.minimum(qm,rm).sum(1);union=torch.maximum(qm,rm).sum(1)+eps
 scalars=[r['global']@q['global'],r['raw']@q['raw'],intersection/union,intersection/(qm.sum()+eps),intersection/(rm.sum(1)+eps),(qm-rm).abs().mean(1),(qs*wq).sum(1),(rs*wr).sum(1),(diagonal*wq).sum(1),(cycle*wq).sum(1),variance,relation,((qs>.5)*wq).sum(1),((rs>.5)*wr).sum(1),mean.norm(dim=1),(rm.mean(1)-qm.mean()).abs()]
 return torch.cat([torch.stack(scalars,1),(qm-rm).abs(),diagonal],1).nan_to_num(0,posinf=0,neginf=0)

class Scorer(torch.nn.Module):
 def __init__(self,dimension=96):
  super().__init__();self.register_buffer('mean',torch.zeros(dimension));self.register_buffer('std',torch.ones(dimension));self.layers=torch.nn.Sequential(torch.nn.Linear(dimension,64),torch.nn.SiLU(),torch.nn.Dropout(.15),torch.nn.Linear(64,32),torch.nn.SiLU(),torch.nn.Linear(32,1))
 def forward(self,x):
  scores=self.layers(((x-self.mean)/self.std).clamp(-8,8)).squeeze(-1)
  # Require supporting evidence across several nearby reference views.
  return scores.topk(min(3,scores.shape[-1]),dim=-1).values.mean(-1)
