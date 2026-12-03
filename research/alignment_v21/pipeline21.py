from geometry21 import *
from model21 import LocalDescriptor
from pipeline20 import Pipeline20
def grid_features(f,mask,limit=1200):
 h,w=f.shape[-2:];mask=cv2.resize(mask.astype('uint8'),(w,h),interpolation=cv2.INTER_NEAREST)>0;yy,xx=np.where(mask);ids=np.arange(len(xx))
 if len(ids)>limit:ids=np.linspace(0,len(ids)-1,limit).astype(int);yy=yy[ids];xx=xx[ids]
 xy=np.stack([xx,yy],1).astype('float32')*223/(w-1);return f[:,yy,xx].T,xy
def estimate(qxy,xyz,K,confidence):
 if len(qxy)<8:return {'accepted':False,'reason':'few_mutual_matches','matches':len(qxy)}
 cv2.setRNGSeed(20261129)
 ok,rv,tv,inliers=cv2.solvePnPRansac(xyz.astype('float64'),qxy.astype('float64'),K,None,iterationsCount=500,reprojectionError=5.,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
 if not ok or inliers is None:return {'accepted':False,'reason':'pnp_failed','matches':len(qxy)}
 ii=inliers[:,0];ratio=len(ii)/len(qxy);coverage=float(cv2.contourArea(cv2.convexHull(qxy[ii]))/(224*224)) if len(ii)>2 else 0.
 if len(ii)>=6:rv,tv=cv2.solvePnPRefineLM(xyz[ii].astype('float64'),qxy[ii].astype('float64'),K,None,rv,tv)
 pred,_=cv2.projectPoints(xyz,rv,tv,K,None);err=np.linalg.norm(pred[:,0]-qxy,axis=1);rr=cv2.Rodrigues(rv)[0];positive=float(np.mean((xyz@rr.T+tv[:,0])[:,2]>0));median=float(np.median(err[ii]));accepted=len(ii)>=8 and ratio>=.2 and coverage>=.025 and positive>=.95 and median<=4
 return {'accepted':bool(accepted),'reason':'pnp_candidate' if accepted else 'weak_geometry','matches':len(qxy),'inliers':len(ii),'inlier_ratio':ratio,'coverage':coverage,'median_inlier_px':median,'rotation_world_to_camera':rr.tolist(),'translation':tv[:,0].tolist(),'rank_score':float(len(ii)*np.mean(confidence[ii])/(1+median/5)),'positive_depth_fraction':positive}
class Pipeline21:
 def __init__(self):
  self.old=Pipeline20();self.model=LocalDescriptor().cuda().eval();self.model.load_state_dict(torch.load(ROOT/'results/local.pt',weights_only=True,map_location='cpu')['state']);self.focal=read(ROOT/'source/training-camera.json')['normalized_focal'];self.cache={}
 @torch.inference_mode()
 def references(self,seq,meshpath,records):
  if seq not in self.cache:
   self.cache.clear();self.old.references.clear();m=normalized_mesh(meshpath);images=[];masks=[];surfaces=[]
   for t in records:
    a,mask,xyz,_=template(m,t);images.append(a);masks.append(mask);surfaces.append(xyz)
   fs=torch.cat([self.model(torch.stack([tensor(a) for a in images[i:i+24]]).cuda().float()) for i in range(0,len(images),24)]);coarse=F.normalize(F.interpolate(fs,(14,14),mode='bilinear',align_corners=False),dim=1);cm=torch.tensor(np.stack([cv2.resize(a,(14,14),interpolation=cv2.INTER_NEAREST) for a in masks]),device='cuda').flatten(1)>0
   self.cache[seq]={'mesh':m,'features':fs,'coarse':coarse.flatten(2),'coarse_mask':cm,'images':images,'masks':masks,'surfaces':surfaces}
  return self.cache[seq]
 @torch.inference_mode()
 def predict(self,path,seq,meshpath,records,top_global=16,top_local=8):
  oldrecords=[{**r,'path':str(Path(r['path']).resolve())} for r in records];old=self.old.predict(path,seq,oldrecords);photo=rgb(path);q,mask,A=crop(photo,old['foreground'],.4);query=self.model(tensor(q)[None].cuda().float())[0];ref=self.references(seq,meshpath,records)
  # Retrieve using frozen v20 plus learned local appearance. No GT at inference.
  oldref=self.old.reference(seq,oldrecords);v20q=self.old.encoder(tensor(old['view_input'])[None].cuda().float()).cpu()[0];from view20 import mask_descriptor,render_mask
  # Use the same silhouette descriptor as v20, rather than a different mask crop.
  from view20 import make_input
  _,_,md,_=make_input(photo,old['foreground'],.4);global_scores=v20q@oldref['embeddings'].T+.3*(torch.from_numpy(md)@oldref['mask_descriptors'].T)
  cq=F.normalize(F.interpolate(query[None],(14,14),mode='bilinear',align_corners=False),dim=1)[0].flatten(1);qm=torch.tensor(cv2.resize(mask,(14,14),interpolation=cv2.INTER_NEAREST).reshape(-1)>0,device='cuda');sim=ref['coarse'].transpose(1,2)@cq;sim=sim.masked_fill(~ref['coarse_mask'][:,:,None],-2);scores=sim[:,:,qm].max(1).values.mean(1) if qm.any() else torch.zeros(len(records),device='cuda');candidates=sorted(set(global_scores.topk(top_global).indices.tolist()+scores.topk(top_local).indices.tolist()));qf,qxy=grid_features(query,mask);K=A@np.array([[self.focal[0]*photo.shape[1],0,photo.shape[1]/2],[0,self.focal[1]*photo.shape[0],photo.shape[0]/2],[0,0,1.]])
  fits=[]
  if len(qxy)>=8:
   for k in candidates:
    rf,rxy=grid_features(ref['features'][k],ref['masks'][k]);ss=qf@rf.T
    if ss.shape[1]<2:continue
    vals,ids=ss.topk(2,dim=1);back=ss.argmax(0);qi=torch.arange(len(qxy),device='cuda');keep=(back[ids[:,0]]==qi)&(vals[:,0]>.3)&((vals[:,0]-vals[:,1])>.003);qi=qi[keep];ri=ids[keep,0];confidence=vals[keep,0]
    if len(qi)>256:ii=confidence.topk(256).indices;qi=qi[ii];ri=ri[ii];confidence=confidence[ii]
    rpos=np.rint(rxy[ri.cpu().numpy()]).astype(int);xyz=ref['surfaces'][k][rpos[:,1],rpos[:,0]];fit=estimate(qxy[qi.cpu().numpy()],xyz,K,confidence.cpu().numpy());fit['template']=k;fits.append(fit)
  good=[f for f in fits if f['accepted']];best=max(good,key=lambda f:f['rank_score']) if good else None
  if best:
   rot=np.array(best['rotation_world_to_camera']);pos=-rot.T@np.array(best['translation']);direction=pos/np.linalg.norm(pos);predrot=rot.T;chosen=best['template']
  else:direction=np.array(records[old['template']]['direction']);predrot=np.array(records[old['template']]['rotation']);chosen=old['template']
  return {'template':chosen,'fallback_template':old['template'],'direction':direction.tolist(),'rotation_camera_to_world':predrot.tolist(),'registration':best or {'accepted':False,'reason':'no_supported_pose'},'candidates':fits,'crop_matrix':A.tolist(),'approximate_intrinsic_crop':K.tolist(),'candidate_indices':candidates,'can_advance':False}
