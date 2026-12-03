from utils26 import *
from pipeline25 import Pipeline25
from geometry26 import install
from region23 import QualityHead,region_features,ranking
from pipeline24 import decide24
from pipeline23 import overlap
from whole22 import whole_context
from verifier22 import quality
install()
from features26 import install as install_feature_validity
install_feature_validity()

class Pipeline26(Pipeline25):
 def __init__(self,load_region=True,load_pose=True):
  super().__init__(False,False)
  self.base.model.load_state_dict(torch.load(ROOT/'results/local.pt',weights_only=True,map_location='cpu')['state'])
  for name,attribute,outputs,enabled in [('region','region',3,load_region),('pose','posehead',1,load_pose)]:
   if enabled:
    ck=torch.load(ROOT/f'results/{name}.pt',weights_only=True,map_location='cpu');model=QualityHead(ck['dimension'],outputs).cuda().eval();model.load_state_dict(ck['state']);setattr(self,attribute,model)

 # Preserve finite empty-contour features without float32 summation overflow.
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
     edge=cv2.morphologyEx(observed,cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8));dist=cv2.distanceTransform((edge==0).astype('uint8'),cv2.DIST_L2,3);rend_edge=cv2.morphologyEx(mask,cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8))>0;geo.append(min(1,float(dist[rend_edge].mean(dtype=np.float64)/224)) if rend_edge.any() and edge.any() else 1.)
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
