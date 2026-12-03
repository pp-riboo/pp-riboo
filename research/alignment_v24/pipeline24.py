from utils24 import *
from pipeline23 import Pipeline23,decide23,pose_output
from region23 import region_features,ranking,QualityHead
from detector20 import Detector

class Pipeline24(Pipeline23):
 def __init__(self,load_region=True):
  super().__init__();self.previous_region=self.region
  self.replay_detector=Detector().cuda().eval();self.replay_detector.load_state_dict(torch.load(ROOT/'results/detector.pt',weights_only=True,map_location='cpu')['state'])
  if load_region:
   ck=torch.load(ROOT/'results/region.pt',weights_only=True,map_location='cpu');self.region=QualityHead(ck['dimension']).cuda().eval();self.region.load_state_dict(ck['state'])
 @torch.inference_mode()
 def proposals24(self,path,photo):
  fg=self.base.old.detector(tensor(cv2.resize(photo,(320,320)))[None].cuda().float()).sigmoid()[0,0].cpu().numpy();fg=cv2.resize(fg,(256,256));original=self.proposals.generate(path,photo,fg);masks=list(original);new=self.replay_detector(tensor(cv2.resize(photo,(256,256)))[None].cuda().float()).sigmoid()[0,0].cpu().numpy()
  for threshold in [.25,.5,.75]:
   count,labels,stats,_=cv2.connectedComponentsWithStats((new>threshold).astype('uint8'),8)
   for k in range(1,count):
    area=stats[k,cv2.CC_STAT_AREA]/new.size
    if .005<=area<=.85:
     ma=(labels==k).astype('uint8')
     if not any((ma.astype(bool)&m.astype(bool)).sum()/max(1,(ma.astype(bool)|m.astype(bool)).sum())>.92 for m in masks):masks.append(ma)
  return np.stack(masks),fg,len(original)
 @torch.inference_mode()
 def predict24(self,path,seq,mesh,refs,baseline=None):
  photo=rgb(path);bank=self.reference(seq,mesh,refs);self.reference_bank=bank
  if baseline is None:baseline=self.base.predict(path,seq,mesh,refs)
  masks,fg,nold=self.proposals24(path,photo);features,crops,old_scores=region_features(self,photo,masks,fg);scores=ranking(self.region(features.cuda())).cpu().numpy();ranked=int(scores.argmax());previous=int(ranking(self.previous_region(features[:nold].cuda())).argmax());candidates=[{**f,'proposal':0,'crop_matrix':baseline['crop_matrix'],'approximate_intrinsic_crop':baseline['approximate_intrinsic_crop']} for f in baseline['candidates'] if f['accepted']]
  for k in sorted({previous,ranked}-{0}):
   q,cm,A=crops[k];candidates.extend({**f,'proposal':k} for f in self.region_fits(photo,cm,A,q,bank,refs) if f['accepted'])
  pf,valid=self.candidate_features(photo,bank,candidates,masks,ranked,scores)
  if len(pf):
   values=self.posehead(pf.cuda()).sigmoid()[:,0].cpu().tolist()
   for c,s,ok in zip(candidates,values,valid):c['support_score']=float(s) if ok else 0.
  return {'baseline':{k:baseline[k] for k in ['template','fallback_template','direction','rotation_camera_to_world','crop_matrix','approximate_intrinsic_crop']},'candidates':candidates,'proposal_scores':scores.tolist(),'ranked_proposal':ranked,'previous_ranked_proposal':previous,'old_proposals':nold,'masks':masks,'pose_features':pf,'pose_valid':valid,'can_advance':False}

def decide24(raw,policy):
 out=decide23(raw,policy['threshold'],policy['min_frame'])
 if not out['registration']['accepted'] or policy.get('ambiguity_margin',0)<=0:return out
 best=out['registration'];rr=np.array(best['rotation_world_to_camera'])
 for c in raw['candidates']:
  if c.get('support_score',0)<best['support_score']-policy['ambiguity_margin'] or c['frame_fraction']<policy['min_frame'] or c['positive_fraction']<.99:continue
  angle=float(np.degrees(np.arccos(np.clip((np.trace(rr@np.array(c['rotation_world_to_camera']).T)-1)/2,-1,1))))
  if angle>45:return {**raw['baseline'],'registration':{'accepted':False,'reason':'competing_whole_shape_orientations','angle':angle},'selected_proposal':raw['ranked_proposal'],'can_advance':False}
 return out
