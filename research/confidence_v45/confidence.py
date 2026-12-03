"""Scene-level confidence; the v44 proposal generator and ranking stay frozen."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'region_v44'))
from selected_regions import *

@torch.inference_mode()
def confidence_features(features,ranker,directions):
 """Return the fixed rank winner and evidence for accepting that winner.

 No boxes, ground truth, model identity, or product-specific thresholds enter here.
 """
 if len(features)==0 or not torch.isfinite(features).all():return None
 x=((features-ranker.mean)/ranker.std).clamp(-8,8);view=ranker.layers(x).squeeze(-1);rank=view.topk(3,dim=1).values.mean(1);i=int(rank.argmax());v=view[i];order=v.argsort(descending=True);z=features[i];p=v.softmax(0);d=directions.to(v.device);nearest=(d@d[order[0]])>.86
 other=torch.cat([rank[:i],rank[i+1:]]);second=other.max() if len(other) else rank.new_tensor(0.);has_other=rank.new_tensor(float(len(other)>0));margin=(rank[i]-second)*has_other
 scalars=torch.stack([rank[i],second,margin,rank.new_tensor(np.log1p(len(rank))),has_other,rank.mean(),rank.std(unbiased=False),rank.softmax(0)[i],v[order[0]],v.median(),v.std(unbiased=False),-(p*p.clamp(min=1e-8).log()).sum()/np.log(len(v)),(p[:,None]*d).sum(0).norm(),p[nearest].sum(),v[nearest].mean(),v[~nearest].mean(),(z[order[:3],2].mean()),(z[order[:3],9].mean()),(z[order[:3],10].mean()),(z[order[:3],11].mean())])
 result=torch.cat([scalars,z[order[:3]].mean(0),z.mean(0),z[:,:16].std(0,unbiased=False)]).float()
 return i,result,rank

class Confidence(torch.nn.Module):
 def __init__(self,dimension):
  super().__init__();self.register_buffer('mean',torch.zeros(dimension));self.register_buffer('std',torch.ones(dimension));self.layers=torch.nn.Sequential(torch.nn.Linear(dimension,64),torch.nn.SiLU(),torch.nn.Dropout(.1),torch.nn.Linear(64,32),torch.nn.SiLU(),torch.nn.Linear(32,1));torch.nn.init.zeros_(self.layers[-1].weight);torch.nn.init.zeros_(self.layers[-1].bias)
 def forward(self,x):return x[:,0].clamp(-12,12)+self.layers(((x-self.mean)/self.std).clamp(-8,8)).squeeze(1)

class CalibratedRegions:
 def __init__(self):
  self.regions,_=load_selected();self.directions=torch.tensor(read(HERE/'reference-directions.json'),dtype=torch.float32).cuda();lock=read(HERE/'frozen.json');self.models=[]
  for row in lock['models']:
   p=HERE/row['path'];assert sha(p)==row['sha256'];ck=torch.load(p,weights_only=True,map_location='cpu');m=Confidence(ck['dimension']).cuda().eval();m.load_state_dict(ck['state']);self.models.append(m)
  self.gate=lock['policy']['gate']
 @torch.inference_mode()
 def decide(self,proposals,bank):
  if not proposals:return dict(chosen=None,baseline_chosen=None,index=None,confidence=None,rank_scores=[])
  features=torch.stack([pair_features(p['descriptor'],bank) for p in proposals]);out=confidence_features(features,self.regions.head,self.directions)
  if out is None:return dict(chosen=None,baseline_chosen=None,index=None,confidence=None,rank_scores=[])
  i,x,rank=out;score=float(torch.stack([m(x[None]).sigmoid()[0] for m in self.models]).mean());old_score=float(rank[i].sigmoid());return dict(chosen=proposals[i] if score>=self.gate else None,baseline_chosen=proposals[i] if old_score>=.2 else None,index=i,confidence=score,rank_scores=rank.sigmoid().cpu().tolist())
