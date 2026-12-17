"""V5 camera verification. No input contains a target camera, label, or changed part."""
from pathlib import Path
import sys,os,json,time,math,itertools
from types import SimpleNamespace as NS
import numpy as np,cv2,torch
from PIL import Image,ImageOps
base=Path(__file__).resolve().parent
from pathlib import Path
import pose_core as c
c.initialize37()
def unpack(p):return np.asarray(p['R'],float),np.asarray(p['T'],float),float(p['f'])
def pack(x):
 r,t,f=x
 return {'R':r.tolist(),'T':t.tolist(),'f':float(f)}
def degrees(r,s):return float(np.degrees(np.arccos(np.clip(((r*s).sum()-1)*.5,-1,1))))
def project(x,p):
 r,t,f=p;xyz=x@r+t
 return (1+xyz[:,:2]*(f/xyz[:,2:]))*256
def fields(rgb,obs):
 # Uniform backdrop via border samples. For textured scenes use predicted foreground.
 img=c.canvas28(rgb)[0].astype('f')/255
 edge=np.concatenate([img[0],img[-1],img[:,0],img[:,-1]])
 bg=np.median(edge,0)
 flat=np.quantile(np.max(abs(edge-bg),1),.95)<.033 and np.std(img)>.018
 if flat:
  fg=(np.max(abs(img-bg),2)>.032).astype('u1')
  n,lbl,st,_=cv2.connectedComponentsWithStats(fg)
  large=st[:,4]>max(12,st[1:,4].max(initial=0)*.002)
  large[0]=False
  fg=large[lbl].astype('f')
  if not .006<fg.mean()<.87:flat=False
 if not flat:
  if obs is None:return None
  fg=cv2.resize(obs['combined'][0,1].astype('f'),(384,384)).clip(0,1)
 binary=fg>.48
 y,x=np.where(binary)
 if len(x)<180:return None
 lo=np.array([x.min(),y.min()]);hi=np.array([x.max(),y.max()])+1
 box=np.r_[((lo+hi)/384-1),np.max(hi-lo)/384].astype('f')
 grad=c.tensor30(img,.78)
 strength=np.sqrt(np.maximum(grad[:,:,0]+grad[:,:,2],0))
 strength=cv2.GaussianBlur(np.minimum(strength/.060,1),(5,5),.68)
 obs2=np.zeros((1,8,192,192),'f')
 obs2[0,:2]=cv2.resize(fg,(192,192),interpolation=cv2.INTER_AREA)
 obs2[0,3]=cv2.resize(strength,(192,192))
 obs2[0,4]=1
 return NS(img=img,fg=fg,binary=binary,box=box,flat=bool(flat),edge=strength,obs=dict(box=box[None],combined=obs2))
def viewscore(g,ctx,pose):
 r,t,f=pose
 if not 0.6<f<15 or not np.isfinite(t).all() or (g.x@r[:,2]).min()+t[2]<=.02:return None
 face=c.raster29(g,r,t,384,f)
 mask=face>=0
 if mask.sum()<100:return None
 idx=np.where(mask,g.owner[face],0).astype('f')
 # Support for outer boundary and independent internal outlines from observed RGB.
 m=mask.astype('u1')
 border=mask&(cv2.erode(m,None)==0)
 inside=(cv2.erode(m,np.ones((5,5),'u1'))>0)&(cv2.dilate(idx,None)!=cv2.erode(idx,None))
 e=ctx.edge
 rim=float(e[border].mean()) if border.any() else 0.
 inner=float(e[inside].mean()) if inside.any() else 0.
 iou=float(np.sum(mask&ctx.binary)/np.sum(mask|ctx.binary))
 q=NS(visible=ctx.fg,cover=np.zeros_like(ctx.fg),rgb=ctx.img)
 color=float(c.color32(g,NS(mask=mask,ids=idx.astype('i')),q))
 score=.35*iou+.28*rim+.16*inner+.21*color
 return dict(score=float(score),iou=iou,rim=rim,inner=inner,color=color)
def starts(g,ctx,initial):
 # Grid is independent from the team's 26 demo views. Include measured
 # solutions, their object-frame half turns and jitter around the coarse peaks.
 obj=c.samples29(g,24000)
 crops=c.f29(ctx.box)[None]
 basis=[c.basis23(az,-el,roll).T for az in range(0,360,12) for el in range(8,89,12) for roll in (-12,0,12)]
 flips=[np.diag(x) for x in ((1,1,1),(1,-1,-1),(-1,1,-1),(-1,-1,1))]
 for r,t,f in initial:basis.extend([u@r for u in flips])
 rot=c.f29(np.stack(basis)).repeat_interleave(3,dim=0)
 focal=c.f29([1.75,2.7,4.4]).repeat(len(basis))
 rng=torch.Generator(device='cuda').manual_seed(781)
 for it,(size,points,keep,spread) in enumerate([(46,11500,16,4.5),(58,18000,9,2.2),(66,24000,6,.95),(72,24000,4,0)]):
  # Project into full frame and score visibility plus surface colors.
  fg=c.f29(cv2.resize(ctx.fg,(size,size),interpolation=cv2.INTER_AREA))
  target=c.f29(cv2.resize(ctx.img,(size,size),interpolation=cv2.INTER_AREA)).permute(2,0,1)
  def feat(v):
   lum=v.mean(-3,keepdim=True)
   return torch.cat([(v-lum)/(.25+lum),.78*lum],-3)
  target=feat(target)
  t=c.translation29(obj.hull,rot,crops,focal,cycles=6)
  scores=[]
  for a in range(0,len(rot),128):
   sl=slice(a,a+128)
   q=c.zbuffer29(obj,rot[sl],t[sl],c.f29([[0,0,1]]),size,points,focal[sl],True)
   mask=q[:,0].clip(0,1)
   overlap=mask*fg
   total=overlap.sum((1,2))
   dice=2*total/(mask.sum((1,2))+fg.sum()+1)
   col=feat(q[:,5:8]/mask[:,None].clamp_min(.15))
   delta=col-target
   shift=(delta*overlap[:,None]).sum((2,3))/(total[:,None]+1)
   delta=(delta-shift[:,:,None,None].clamp(-.2,.2)).abs().sum(1)
   chroma=(((1.-delta*1.35).clamp(0,1))*overlap).sum((1,2))/(total+1)
   scores.append(dice+.46*chroma)
  score=torch.cat(scores)
  ids=c.diverse29(score[None],rot,keep,[22.,13.,6.,3.][it])[0]
  rot,focal,t=rot[ids],focal[ids],t[ids]
  if spread:
   k=44
   jitter=torch.randn((keep,k,4),device='cuda',generator=rng)
   jitter[:,0]=0
   rot=(rot[:,None]@c.exp29(jitter[:,:,:3]*math.radians(spread))).reshape(-1,3,3)
   focal=(focal[:,None]*(jitter[:,:,3]*spread*.045).exp()).clamp(1.12,8).flatten()
 return [(np.float64(r),np.float64(v),float(f)) for r,v,f in zip(rot.cpu().numpy(),t.cpu().numpy(),focal.cpu().numpy())]
@torch.inference_mode()
def estimate(g,rgb,initial,obs=None):
 ctx=fields(rgb,obs)
 if ctx is None:return dict(status='RETAKE',reason='foreground',pose=initial,changed=False)
 original=unpack(initial)
 seeds=[original]+[unpack(p) for p in initial.get('alternatives',[])]
 candidates=[]
 def add(p,method):
  grade=viewscore(g,ctx,p)
  if grade:candidates.append((grade['score'],method,p,grade))
 for i,pose in enumerate(seeds):add(pose,'original' if not i else 'alternative')
 if not candidates:return dict(status='RETAKE',reason='invalid_projection',pose=initial,changed=False)
 first=candidates[0][3]
 # A high model support on its own cannot suppress the independent search.
 search=(first['iou']<.942 or first['rim']<.70 or first['inner']<.42 or first['color']<.48 or initial['support']<.87 or g.count<4)
 r,t,f=original
 for d in [(1,-1,-1),(-1,1,-1),(-1,-1,1)]:add((np.diag(d)@r,t,f),'flip')
 search=search or first['rim']<.78 or any(x[0]>first['score']-.035 and degrees(x[2][0],r)>55 for x in candidates)
 if search:
  for proposal in starts(g,ctx,seeds):add(proposal,'search')
  ref=c.reference30(g)
  for _,name,p,a in sorted(candidates,key=lambda x:-x[0])[:3]:
   if a['iou']<.46:continue
   try:
    v=c.trace35(ref,(ctx.img*255).astype('u1'),ctx.obs,0,*p)
    add((v['rot'],v['t'],v['focal']),name+'+refine')
   except (AssertionError,np.linalg.LinAlgError,ValueError):continue
  for step in range(2):
   _,m,p,a=max(candidates,key=lambda z:z[0])
   if a['iou']>.988 and a['rim']>.9:break
   try:
    v=c.trace35(ref,(ctx.img*255).astype('u1'),ctx.obs,0,*p)
    add((v['rot'],v['t'],v['focal']),m+'+fine')
    if max(candidates,key=lambda z:z[0])[0]-a['score']<.0005:break
   except (AssertionError,np.linalg.LinAlgError,ValueError):break
 candidates.sort(key=lambda x:-x[0])
 score,method,best,quality=candidates[0]
 other=next((x for x in candidates if degrees(x[2][0],best[0])>55),None)
 margin=score-other[0] if other else 1.
 reason=[]
 if g.count<2:reason.append('single_part')
 if quality['iou']<.84 or quality['rim']<.63 or quality['score']<.665:reason.append('weak_edges')
 if not ctx.flat and quality['iou']<.88:reason.append('uncertain_foreground')
 if margin<.028:reason.append('ambiguous_orientation')
 if not ctx.flat and initial['support']<.70:reason.append('low_support')
 return dict(status='RETAKE' if reason else 'READY',reason=','.join(reason),pose=pack(best),changed=method!='original',source=method,score=quality,first=first,independent_search=search,margin=margin,turn=degrees(best[0],original[0]),flat=ctx.flat)
def infer(vision,g,rgb):
 frame,meta=c.canvas28(rgb)
 obs=c.see37(frame[None],vision)
 q=c.fit38(g,frame[None],obs)
 poses=[pack((r,t,f)) for r,t,f in zip(q['rot'][0],q['t'][0],q['focal'][0])]
 p=dict(**poses[0],alternatives=poses[1:],support=float(c.confidence34(q)[0]))
 result=estimate(g,rgb,p,obs)
 result.update(original=p,letterbox=meta)
 return result
