from utils25 import *
from geometry25 import install
install()
from pipeline24 import Pipeline24,decide24
from region23 import QualityHead,region_features,ranking

class Pipeline25(Pipeline24):
 def __init__(self,load_region=True,load_pose=True):
  super().__init__(False)
  self.region=self.previous_region
  for name,attribute,outputs,enabled in [('region','region',3,load_region),('pose','posehead',1,load_pose)]:
   if enabled:
    ck=torch.load(ROOT/f'results/{name}.pt',weights_only=True,map_location='cpu');m=QualityHead(ck['dimension'],outputs).cuda().eval();m.load_state_dict(ck['state']);setattr(self,attribute,m)
  # During preparation the inherited head is diagnostic only; features are retrained below.
 @torch.inference_mode()
 def proposals24(self,path,photo):
  masks,old,n=super().proposals24(path,photo);new=self.replay_detector(tensor(cv2.resize(photo,(256,256)))[None].cuda().float()).sigmoid()[0,0].cpu().numpy();return masks,np.maximum(old,new),n
 def predict24(self,*args,**kwargs):
  # Parent calls the inherited diagnostic head during preparation and the
  # newly trained head at inference. Preparation scores never approve a step.
  return super().predict24(*args,**kwargs)
