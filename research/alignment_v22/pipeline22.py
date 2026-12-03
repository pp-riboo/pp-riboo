from utils22 import *
from pipeline21 import Pipeline21,grid_features,estimate
from geometry21 import crop,normalized_mesh
from whole22 import whole_context
from verifier22 import WholeVerifier,quality
from view20 import SpatialView,mask_descriptor,render_mask
from proposals22 import Proposals
class Pipeline22:
 def __init__(self):
  self.base=Pipeline21();self.ranker=SpatialView().cuda().eval();self.ranker.load_state_dict(torch.load(ROOT/'results/ranker.pt',weights_only=True,map_location='cpu')['state']);self.verifier=WholeVerifier().cuda().eval();self.verifier.load_state_dict(torch.load(ROOT/'results/verifier.pt',weights_only=True,map_location='cpu')['state']);self.proposals=Proposals();self.refseq=None
 @torch.inference_mode()
 def reference(self,seq,mesh,refs):
  bank=self.base.references(seq,mesh,refs)
  if self.refseq!=seq:
   self.refseq=seq;self.rankrefs=torch.cat([self.ranker(torch.stack([tensor(a) for a in bank['images'][i:i+32]]).cuda().float()) for i in range(0,len(refs),32)]);self.oldrefs=self.base.old.reference(seq,refs)
  return bank
 @torch.inference_mode()
 def region_fits(self,photo,mask,A,q,bank,refs):
  masked=q.copy();masked[mask==0]=238;v=self.base.old.encoder(tensor(masked)[None].cuda().float()).cpu()[0];scores=v@self.oldrefs['embeddings'].T+.3*(torch.tensor(mask_descriptor(mask))@self.oldrefs['mask_descriptors'].T);feature=self.base.model(tensor(q)[None].cuda().float())[0];cq=F.normalize(F.interpolate(feature[None],(14,14),mode='bilinear',align_corners=False),dim=1)[0].flatten(1);qm=torch.tensor(cv2.resize(mask,(14,14),interpolation=cv2.INTER_NEAREST).flatten()>0,device='cuda');sim=bank['coarse'].transpose(1,2)@cq;sim=sim.masked_fill(~bank['coarse_mask'][:,:,None],-2);local=sim[:,:,qm].max(1).values.mean(1) if qm.any() else torch.zeros(len(refs),device='cuda');indices=sorted(set(scores.topk(8).indices.tolist()+local.topk(6).indices.tolist()));qf,qxy=grid_features(feature,mask);K=A@np.array([[self.base.focal[0]*photo.shape[1],0,photo.shape[1]/2],[0,self.base.focal[1]*photo.shape[0],photo.shape[0]/2],[0,0,1.]]);out=[]
  if len(qxy)<8:return out
  for k in indices:
   rf,rxy=grid_features(bank['features'][k],bank['masks'][k]);ss=qf@rf.T
   if ss.shape[1]<2:continue
   vals,jj=ss.topk(2,dim=1);back=ss.argmax(0);ii=torch.arange(len(qxy),device='cuda');keep=(back[jj[:,0]]==ii)&(vals[:,0]>.3)&((vals[:,0]-vals[:,1])>.003);ii=ii[keep];jj=jj[keep,0];conf=vals[keep,0]
   if len(ii)>256:kk=conf.topk(256).indices;ii=ii[kk];jj=jj[kk];conf=conf[kk]
   pos=np.rint(rxy[jj.cpu().numpy()]).astype(int);xyz=bank['surfaces'][k][pos[:,1],pos[:,0]];fit=estimate(qxy[ii.cpu().numpy()],xyz,K,conf.cpu().numpy());fit.update(template=k,crop_matrix=A.tolist(),approximate_intrinsic_crop=K.tolist());out.append(fit)
  return out
 @torch.inference_mode()
 def predict(self,path,seq,mesh,refs,baseline=None):
  photo=rgb(path);bank=self.reference(seq,mesh,refs)
  if baseline is None:baseline=self.base.predict(path,seq,mesh,refs)
  foreground=self.base.old.detector(tensor(cv2.resize(photo,(320,320)))[None].cuda().float()).sigmoid()[0,0].cpu().numpy();foreground=cv2.resize(foreground,(256,256));masks=self.proposals.generate(path,photo,foreground);arrays=[];crops=[]
  for mask in masks:
   q,cm,A=crop(photo,mask,.5);im=q.copy();im[cm==0]=238;arrays.append(im);crops.append((q,cm,A))
  emb=torch.cat([self.ranker(torch.stack([tensor(a) for a in arrays[i:i+32]]).cuda().float()) for i in range(0,len(arrays),32)]);similarity=(emb@self.rankrefs.T).topk(3,dim=1).values.mean(1).cpu().numpy();order=np.argsort(-similarity);chosen=[]
  for k in order:
   if k==0:continue
   if any((masks[k].astype(bool)&masks[j].astype(bool)).sum()/max(1,(masks[k].astype(bool)|masks[j].astype(bool)).sum())>.7 for j in chosen):continue
   chosen.append(int(k))
   if len(chosen)==2:break
  candidates=[{**f,'proposal':0,'crop_matrix':baseline['crop_matrix'],'approximate_intrinsic_crop':baseline['approximate_intrinsic_crop']} for f in baseline['candidates'] if f['accepted']]
  for k in chosen:
   q,cm,A=crops[k];candidates.extend({**f,'proposal':k} for f in self.region_fits(photo,cm,A,q,bank,refs) if f['accepted'])
  contexts=[];valid=[]
  for c in candidates:
   A=np.array(c['crop_matrix']);K=np.linalg.inv(A)@np.array(c['approximate_intrinsic_crop']);ctx=whole_context(photo,bank['mesh'],c['rotation_world_to_camera'],c['translation'],K)
   if ctx is None:c.update(whole_score=0.,frame_fraction=0.,positive_fraction=0.);continue
   c.update(frame_fraction=ctx['frame_fraction'],positive_fraction=ctx['positive_fraction']);contexts.append(ctx);valid.append(c)
  for start in range(0,len(contexts),24):
   cc=contexts[start:start+24];qm=torch.stack([tensor(c['query']) for c in cc]).cuda().float();rm=torch.stack([tensor(c['reference']) for c in cc]).cuda().float();mm=torch.tensor(np.stack([c['mask'] for c in cc])[:,None],device='cuda').float();scores=quality(self.verifier(qm,rm,mm),mm).cpu().tolist()
   for c,s in zip(valid[start:start+24],scores):c['whole_score']=float(s)
  return {'baseline':{k:baseline[k] for k in ['template','fallback_template','direction','rotation_camera_to_world','crop_matrix','approximate_intrinsic_crop']},'candidates':candidates,'proposals':len(masks),'proposal_scores':similarity.tolist(),'ranked_proposal':int(order[0]),'top_proposal_mask':masks[order[0]],'masks':masks,'can_advance':False}
def decide(result,threshold,min_frame=.9):
 choices=[c for c in result['candidates'] if c.get('whole_score',0)>=threshold and c['frame_fraction']>=min_frame and c['positive_fraction']>=.99];out={**result['baseline'],'can_advance':False,'registration':{'accepted':False,'reason':'whole_shape_not_supported'},'selected_proposal':result['ranked_proposal']}
 if choices:
  c=max(choices,key=lambda c:(c['whole_score'],c['rank_score']));rot=np.array(c['rotation_world_to_camera']);pos=-rot.T@np.array(c['translation']);out.update(template=c['template'],direction=(pos/np.linalg.norm(pos)).tolist(),rotation_camera_to_world=rot.T.tolist(),registration=c,selected_proposal=c['proposal'],crop_matrix=c['crop_matrix'],approximate_intrinsic_crop=c['approximate_intrinsic_crop'])
 return out
