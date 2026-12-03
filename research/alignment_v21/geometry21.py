"""Visibility-aware point renderer. Filled pixels carry nearest surface IDs, never inpainted labels."""
from utils21 import *
from render20 import read_mesh,camera
SIZE=224
def crop(image,prob,threshold=.4):
 mask=main_component(prob>threshold);ys,xs=np.where(mask);h,w=image.shape[:2]
 if len(xs)<16:left=top=0;side=max(h,w)
 else:
  cx=(xs.min()+xs.max()+1)/2/mask.shape[1]*w;cy=(ys.min()+ys.max()+1)/2/mask.shape[0]*h
  side=max((xs.max()-xs.min()+1)/mask.shape[1]*w,(ys.max()-ys.min()+1)/mask.shape[0]*h)*1.2;left=cx-side/2;top=cy-side/2
 A=np.array([[SIZE/side,0,-left*SIZE/side],[0,SIZE/side,-top*SIZE/side],[0,0,1.]])
 out=cv2.warpAffine(image,A[:2],(SIZE,SIZE),flags=cv2.INTER_LINEAR,borderValue=(238,238,238))
 full=cv2.resize(mask,(w,h),interpolation=cv2.INTER_NEAREST);cm=cv2.warpAffine(full,A[:2],(SIZE,SIZE),flags=cv2.INTER_NEAREST,borderValue=0)
 return out,cm,A
def normalized_mesh(path):
 m=read_mesh(path);m['vertices']=(m['vertices']-m['center'])/m['diameter'];return m
def render(m,rot,pos,K,size=SIZE):
 v=m['vertices'];q=(v-pos)@rot;uv=q[:,:2]/q[:,2:].clip(1e-8);uv=uv@K[:2,:2].T+K[:2,2];xy=np.rint(uv).astype(int);valid=(q[:,2]>0)&(xy[:,0]>=0)&(xy[:,0]<size)&(xy[:,1]>=0)&(xy[:,1]<size);ids=np.where(valid)[0];order=ids[np.argsort(-q[ids,2])];point=np.full((size,size),-1,np.int32);point[xy[order,1],xy[order,0]]=order
 # Copy the nearest of 3x3 projected samples with the closest z, including its 3D ID.
 dep=np.full((size,size),np.inf,np.float32);ok=point>=0;dep[ok]=q[point[ok],2];filled=point.copy();best=dep.copy()
 for dy in [-1,0,1]:
  for dx in [-1,0,1]:
   shifted=cv2.warpAffine(dep,np.array([[1.,0.,dx],[0.,1.,dy]]),(size,size),flags=cv2.INTER_NEAREST,borderValue=float('inf'));ix=cv2.warpAffine(point,np.array([[1.,0.,dx],[0.,1.,dy]]),(size,size),flags=cv2.INTER_NEAREST,borderValue=-1);take=(shifted<best)&(~ok);filled[take]=ix[take];best[take]=shifted[take]
 mask=filled>=0;im=np.full((size,size,3),238,np.uint8);shade=(180*(.35+.65*np.abs(m['normals']@(-rot[:,2])))).astype('uint8');im[mask]=shade[filled[mask],None];xyz=np.zeros((size,size,3),np.float32);xyz[mask]=v[filled[mask]]
 return im,mask.astype('uint8'),xyz
def ref_camera(t):
 return np.array(t['rotation']),np.array(t['direction'])*1.5,np.array([[227.5,0,112.],[0,227.5,112.],[0,0,1.]])
def template(m,t):
 rot,pos,K=ref_camera(t);im,mask,xyz=render(m,rot,pos,K);a,cm,A=crop(im,mask,.5);xyz=cv2.warpAffine(xyz,A[:2],(SIZE,SIZE),flags=cv2.INTER_NEAREST,borderValue=(0,0,0));return smooth(a,cm),cm,xyz,A@K
def smooth(image,mask):
 out=cv2.medianBlur(image,3);out[mask==0]=238;return out
def project(points,rot,pos,K):
 q=(points-pos)@rot;uv=q[:,:2]/q[:,2:].clip(1e-6);return uv@K[:2,:2].T+K[:2,2],q[:,2]
