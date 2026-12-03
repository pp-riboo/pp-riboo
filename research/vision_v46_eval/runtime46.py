"""Correct native aspect crops and 288-roll gallery, with either frozen or trained CNN."""
from pathlib import Path
import sys,importlib.util
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'region_v44'))
from selected_regions import *
spec=importlib.util.spec_from_file_location('vision46_encoder',RESEARCH/'vision_v46/model.py');encoder_module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=encoder_module;spec.loader.exec_module(encoder_module)

class CorrectedMatching:
 def __init__(self):
  self.regions,_=load_selected();self.encoders={'corrected_parent':encoder_module.load_model(baseline=True),'finetuned':encoder_module.load_model()};self.banks={k:{} for k in self.encoders}
 @torch.inference_mode()
 def bank(self,key,paths):
  if key in self.banks['finetuned']:return
  crops=[]
  for p in paths:
   a=np.array(Image.open(p).convert('RGB'));c,_=crop(a,a.min(2)<225);t=tensor(c);crops.extend([torch.rot90(t,k,(1,2)) for k in range(4)])
  x=torch.stack(crops)
  for method,model in self.encoders.items():self.banks[method][key]=torch.cat([model(b.cuda().float(),role='reference') for b in x.split(32)])
 @torch.inference_mode()
 def scores(self,native,proposals,key):
  if not proposals:return {k:torch.empty((0,288),device='cuda') for k in self.encoders}
  h,w=native.shape[:2];crops=[tensor(crop(native,cv2.resize(p['mask'].astype('uint8'),(w,h),interpolation=cv2.INTER_NEAREST)>0)[0]) for p in proposals];x=torch.stack(crops).cuda().float()
  return {k:model(x,role='query')@self.banks[k][key].T for k,model in self.encoders.items()}

def choose(similarities,policy):
 if not len(similarities):return None,[]
 sims=torch.as_tensor(similarities);score=sims.max(1).values if policy['aggregation']=='max' else sims.topk(3,dim=1).values.mean(1);score=torch.where(torch.isfinite(score),score,torch.full_like(score,-2));i=int(score.argmax())
 return (i if float(score[i])>=policy['gate'] else None),score.cpu().tolist()
