from utils_r1 import *
from pipeline26 import Pipeline26,decide24
from geometry26 import crop

class Recovery(Pipeline26):
 @torch.inference_mode()
 def recover(self,path,photo,raw,seq,mesh,refs):
  p=self.base.old.detector(tensor(cv2.resize(photo,(320,320)))[None].cuda().float()).sigmoid()[0,0].cpu().numpy();foreground=cv2.resize(p,(256,256))>.4;zero=raw['masks'][0]>0
  different=not np.array_equal(foreground,zero);count=len(raw['candidates']);raw['recovery']={'mask_mismatch':different,'original_candidates':count,'added_candidates':0}
  if not different:return raw
  bank=self.reference(seq,mesh,refs);self.reference_bank=bank;q,mask,A=crop(photo,zero,.5)
  fits=[{**c,'proposal':0,'recovered_proposal_zero':True} for c in self.region_fits(photo,mask,A,q,bank,refs) if c['accepted']]
  if fits:
   features,valid=self.candidate_features(photo,bank,fits,raw['masks'],raw['ranked_proposal'],raw['proposal_scores']);assert torch.isfinite(features).all();scores=self.posehead(features.cuda()).sigmoid()[:,0].cpu().tolist()
   for c,s,ok in zip(fits,scores,valid):c['support_score']=float(s) if ok else 0.
   raw['candidates']=raw['candidates']+fits
   if 'pose_features' in raw:raw['pose_features']=torch.cat([raw['pose_features'],features])
   if 'pose_valid' in raw:raw['pose_valid']=raw['pose_valid']+valid
  raw['recovery']['added_candidates']=len(fits);return raw

 def predict(self,path,seq,mesh,refs):
  raw=self.predict24(path,seq,mesh,refs,None)
  return self.recover(path,rgb(path),raw,seq,mesh,refs)
