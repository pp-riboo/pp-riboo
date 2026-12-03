from utils23 import *
from pipeline22 import Pipeline22
from whole22 import whole_context
from verifier22 import quality
from region23 import region_features,model_load,ranking

def overlap(a,b):
 a=a>0;b=b>0;inter=(a&b).sum();return [inter/max(1,(a|b).sum()),inter/max(1,a.sum()),inter/max(1,b.sum())]

def pose_output(baseline,c):
 rr=np.array(c['rotation_world_to_camera']);pos=-rr.T@np.array(c['translation']);return {**baseline,'template':c['template'],'registration':c,'direction':(pos/np.linalg.norm(pos)).tolist(),'rotation_camera_to_world':rr.T.tolist(),'crop_matrix':c['crop_matrix'],'approximate_intrinsic_crop':c['approximate_intrinsic_crop'],'selected_proposal':c['proposal'],'can_advance':False}

class Pipeline23(Pipeline22):
 def __init__(self,load_pose=True):
  super().__init__();self.region,_=model_load('region.pt',3);self.posehead=model_load('pose.pt',1)[0] if load_pose else None
 @torch.inference_mode()
 def candidate_features(self,photo,bank,candidates,masks,ranked,region_scores):
  contexts=[];valid=[];features=[None]*len(candidates);h,w=photo.shape[:2]
  for i,c in enumerate(candidates):
   A=np.array(c['crop_matrix']);K=np.linalg.inv(A)@np.array(c['approximate_intrinsic_crop']);ctx=whole_context(photo,bank['mesh'],c['rotation_world_to_camera'],c['translation'],K)
   if ctx is None:c.update(frame_fraction=0.,positive_fraction=0.);continue
   c.update(frame_fraction=ctx['frame_fraction'],positive_fraction=ctx['positive_fraction']);ctx['candidate_index']=i;contexts.append(ctx);valid.append(i)
  for start in range(0,len(contexts),16):
   cc=contexts[start:start+16];q=torch.stack([tensor(c['query']) for c in cc]).cuda().float();r=torch.stack([tensor(c['reference']) for c in cc]).cuda().float();mm=torch.tensor(np.stack([c['mask'] for c in cc])[:,None],device='cuda').float();whole=quality(self.verifier(q,r,mm),mm).cpu().tolist();fq,fr=self.base.model(torch.cat([q,r])).chunk(2);cos=(fq*fr).sum(1).cpu().numpy()
   for ctx,ss,dense in zip(cc,whole,cos):
    i=ctx['candidate_index'];c=candidates[i];mask=ctx['mask'];geo=[]
    for k in [c['proposal'],ranked,0]:
     full=cv2.resize(masks[k],(w,h),interpolation=cv2.INTER_NEAREST);observed=cv2.warpAffine(full,ctx['A'][:2],(224,224),flags=cv2.INTER_NEAREST,borderValue=0);geo+=overlap(mask,observed)
     edge=cv2.morphologyEx(observed,cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8));dist=cv2.distanceTransform((edge==0).astype('uint8'),cv2.DIST_L2,3);rend_edge=cv2.morphologyEx(mask,cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8))>0;geo.append(min(1,float(dist[rend_edge].mean()/224)) if rend_edge.any() else 1.)
    m=cv2.resize(mask,(dense.shape[1],dense.shape[0]),interpolation=cv2.INTER_NEAREST)>0;values=dense[m];stats=[float(values.mean()),float(values.std()),*np.quantile(values,[.1,.25,.5,.75]).tolist()] if values.size else [0.]*6
    patch=[]
    for ys in np.array_split(np.arange(dense.shape[0]),4):
     for xs in np.array_split(np.arange(dense.shape[1]),4):
      ma=m[np.ix_(ys,xs)];a=dense[np.ix_(ys,xs)]
      if ma.mean()>.2:patch.append(float(a[ma].mean()))
    stats+=[float(np.quantile(patch,.25)) if patch else 0,float(np.min(patch)) if patch else 0]
    features[i]=geo+stats+[ss,ctx['frame_fraction'],ctx['positive_fraction'],min(1,c['matches']/256),min(1,c['inliers']/256),c['inlier_ratio'],c['coverage'],c['median_inlier_px']/5,float(region_scores[c['proposal']]),float(region_scores[ranked]),min(4,ctx['side_pixels']/max(h,w))]
    c['whole_score']=ss
  dimension=31
  assert all(f is None or len(f)==dimension for f in features)
  return torch.tensor([f if f is not None else [0.]*dimension for f in features],dtype=torch.float32).reshape(-1,dimension),[f is not None for f in features]
 @torch.inference_mode()
 def predict23(self,path,seq,mesh,refs,baseline=None):
  photo=rgb(path);bank=self.reference(seq,mesh,refs);self.reference_bank=bank
  if baseline is None:baseline=self.base.predict(path,seq,mesh,refs)
  fg=self.base.old.detector(tensor(cv2.resize(photo,(320,320)))[None].cuda().float()).sigmoid()[0,0].cpu().numpy();fg=cv2.resize(fg,(256,256));masks=self.proposals.generate(path,photo,fg);features,crops,old_scores=region_features(self,photo,masks,fg);scores=ranking(self.region(features.cuda())).cpu().numpy();ranked=int(scores.argmax());candidates=[{**f,'proposal':0,'crop_matrix':baseline['crop_matrix'],'approximate_intrinsic_crop':baseline['approximate_intrinsic_crop']} for f in baseline['candidates'] if f['accepted']]
  if ranked!=0:
   q,cm,A=crops[ranked];candidates.extend({**f,'proposal':ranked} for f in self.region_fits(photo,cm,A,q,bank,refs) if f['accepted'])
  pf,valid=self.candidate_features(photo,bank,candidates,masks,ranked,scores)
  if self.posehead is not None and len(pf):
   values=self.posehead(pf.cuda()).sigmoid()[:,0].cpu().tolist()
   for c,s,ok in zip(candidates,values,valid):c['support_score']=float(s) if ok else 0.
  return {'baseline':{k:baseline[k] for k in ['template','fallback_template','direction','rotation_camera_to_world','crop_matrix','approximate_intrinsic_crop']},'candidates':candidates,'proposal_scores':scores.tolist(),'old_proposal_scores':old_scores.tolist(),'ranked_proposal':ranked,'masks':masks,'pose_features':pf,'pose_valid':valid,'can_advance':False}

def decide23(raw,threshold,min_frame=.75):
 choices=[c for c in raw['candidates'] if c.get('support_score',0)>=threshold and c['frame_fraction']>=min_frame and c['positive_fraction']>=.99]
 if choices:return pose_output(raw['baseline'],max(choices,key=lambda c:(c['support_score'],c['rank_score'])))
 return {**raw['baseline'],'registration':{'accepted':False,'reason':'whole_geometry_support_insufficient'},'selected_proposal':raw['ranked_proposal'],'can_advance':False}

def old_gate_ablation(raw,policy):
 copy={**raw,'candidates':[{**c,'support_score':c.get('whole_score',0.)} for c in raw['candidates']]}
 return decide23(copy,policy['threshold'],policy['min_frame'])
