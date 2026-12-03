from utils22 import *
from geometry21 import render,smooth,project,normalized_mesh
def whole_context(photo,m,rotation_wc,translation,Kfull):
 rr=np.array(rotation_wc);t=np.array(translation);position=-rr.T@t;uv,z=project(m['vertices'],rr.T,position,Kfull);positive=z>1e-5;h,w=photo.shape[:2];inside=positive&(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h);fraction=float(inside.mean())
 if positive.sum()<20:return None
 pts=uv[positive];lo=pts.min(0);hi=pts.max(0);side=float(max(hi-lo)*1.2);center=(hi+lo)/2
 if not np.isfinite(side) or side<4 or side>max(h,w)*6:return None
 A=np.array([[224/side,0,-(center[0]-side/2)*224/side],[0,224/side,-(center[1]-side/2)*224/side],[0,0,1.]])
 query=cv2.warpAffine(photo,A[:2],(224,224),borderValue=(238,238,238));ref,mask,xyz=render(m,rr.T,position,A@Kfull);ref=smooth(ref,mask)
 return {'query':query,'reference':ref,'mask':mask,'xyz':xyz,'A':A,'frame_fraction':fraction,'positive_fraction':float(positive.mean()),'side_pixels':side}
def dense_truth(context,m,pose,Ktrue,object_side,wrong_target=False):
 mask=context['mask']>0;out=np.zeros((224,224),np.float32)
 if wrong_target:return out
 xyz=context['xyz'][mask];position=(pose[:3,3]-m['center'])/m['diameter'];uv,z=project(xyz,pose[:3,:3],position,context['A']@Ktrue);yy,xx=np.where(mask);dist=np.linalg.norm(uv-np.stack([xx,yy],1),axis=1)*224/(context['A'][0,0]*object_side);out[mask]=np.clip((10-dist)/5,0,1)*(z>0);return out
