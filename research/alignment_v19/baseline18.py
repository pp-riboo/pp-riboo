"""Frozen v18 operations; cache only target reference computations, no labels."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'external_v18'))
import predict as original
from common import normalize,encoder,torch,F,np,Image
from geometry import rgb,descriptor,align,warp,crop_box
from foreground_alignment import fg_descriptor,select
from segment import Segment

class Frozen18:
 def __init__(self):
  self.base=encoder(torch.load(HERE.parent/'lego_mad_v2/weights/resnet18-f37072fd.pth',weights_only=True,map_location='cpu')).cuda().eval();self.seg=Segment().cuda().eval();self.seg.load_state_dict(torch.load(HERE.parent/'calibration_v15/results/segmentation.pt',weights_only=True,map_location='cpu')['state']);self.models=[];self.selection=original.read(HERE.parent/'external_v18/results/selection-before-external.json');self.refs={}
  for b in self.selection['members']:
   p=HERE.parent/'external_v18/results'/b['checkpoint'];assert original.sha(p)==b['sha256'];m=original.PairClassifier().cuda().eval();m.load_state_dict(torch.load(p,weights_only=True,map_location='cpu')['state']);self.models.append(m)
 @torch.inference_mode()
 def scores(self,pairs):return torch.stack([original.infer(m,pairs) for m in self.models]).mean(0).sigmoid()
 @torch.inference_mode()
 def reference(self,sequence,records):
  if sequence in self.refs:return self.refs[sequence]
  arrays=[rgb(HERE/r['path'])[0] for r in records];e=[];p=[]
  for j in range(0,len(arrays),16):
   x=torch.stack([torch.from_numpy(a).permute(2,0,1) for a in arrays[j:j+16]]).cuda().float();e.append(F.normalize(self.base(normalize(x)),dim=1).cpu());p.append(F.interpolate(self.seg(F.interpolate(x,(256,256),mode='bilinear',align_corners=False)).sigmoid(),(96,96),mode='bilinear',align_corners=False).cpu())
  prob=torch.cat(p);d={'images':arrays,'embeddings':torch.cat(e),'probabilities':prob,'fg_descriptors':[None]*len(arrays),'descriptors':[None]*len(arrays)};self.refs[sequence]=d;return d
 @torch.inference_mode()
 def predict(self,photo,sequence,records):
  ref=self.reference(sequence,records);a,size=rgb(photo);x=torch.from_numpy(a.copy()).permute(2,0,1)[None].cuda().float();e=F.normalize(self.base(normalize(x)),dim=1).cpu()[0];ids=sorted(range(len(records)),key=lambda j:-float(e@ref['embeddings'][j]))[:8];prob=F.interpolate(self.seg(F.interpolate(x,(256,256),mode='bilinear',align_corners=False)).sigmoid(),(96,96),mode='bilinear',align_corners=False).cpu()[0]
  for j in ids:
   if ref['fg_descriptors'][j] is None:ref['fg_descriptors'][j]=fg_descriptor(ref['images'][j],ref['probabilities'][j])
  if ref['descriptors'][ids[0]] is None:ref['descriptors'][ids[0]]=descriptor(ref['images'][ids[0]])
  fallback=align(descriptor(a),ref['descriptors'][ids[0]]);fallback['reference']=str(ids[0]);choice=select(fg_descriptor(a,prob),prob,[(str(j),ref['fg_descriptors'][j],ref['probabilities'][j]) for j in ids],fallback);k=int(choice['reference']);reg=choice['registration'];warped,_=warp(ref['images'][k],reg);pair=F.interpolate(torch.cat([x,torch.from_numpy(warped.copy()).permute(2,0,1)[None].cuda().float()],1),(224,224),mode='bilinear',align_corners=False).byte().cpu();score=float(self.scores(pair)[0]);l,t,r,b=crop_box(size);w,h=size;x1,y1,x2,y2=[round(l/w*256),round(t/h*256),round(r/w*256),round(b/h*256)];full=torch.zeros(256,256);full[y1:y2,x1:x2]=F.interpolate(prob.reshape(1,1,96,96),(y2-y1,x2-x1),mode='bilinear',align_corners=False)[0,0];return {'template':k,'registration':reg,'error_score':score,'research_error_flag':score>=self.selection['ensemble_dev']['threshold'],'foreground':full.numpy(),'pair':pair}
