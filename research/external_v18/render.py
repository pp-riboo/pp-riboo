import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'pose_v6/.deps'))
from geometry import *

def main():
 setup();manifest=[]
 for model in range(1,5):
  p=ROOT/f'public/pixie/dataset/model{model}/model{model}.obj';verts=[];faces=[]
  for line in p.read_text().splitlines():
   if line.startswith('v '):verts.append([float(v) for v in line.split()[1:4]])
   elif line.startswith('f '):
    ii=[int(s.split('/')[0])-1 for s in line.split()[1:]]
    for k in range(1,len(ii)-1):faces.append([ii[0],ii[k],ii[k+1]])
  v=np.array(verts);f=np.array(faces);v-=.5*(v.min(0)+v.max(0));v/=np.linalg.norm(v.max(0)-v.min(0));tri=v[f];norm=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);norm/=np.linalg.norm(norm,axis=1,keepdims=True).clip(1e-8);folder=ROOT/'renders'/f'model{model}';folder.mkdir(exist_ok=True)
  for k,(el,az) in enumerate((e,a) for e in [-60,-30,0,30,60,85] for a in range(0,360,30)):
   er,ar=np.radians([el,az]);view=np.array([np.cos(er)*np.cos(ar),np.cos(er)*np.sin(ar),np.sin(er)]);right=np.cross(view,[0,0,1]);right/=np.linalg.norm(right);up=np.cross(right,view);basis=np.stack([right,up,view],1);q=v@basis;xy=q[:,:2];scale=340/max(np.ptp(xy[:,0]),np.ptp(xy[:,1]));xy=(xy-.5*(xy.min(0)+xy.max(0)))*scale+[256,256];xy[:,1]=512-xy[:,1];polys=np.rint(xy[f]).astype('int32');depth=q[f,2].mean(1);shade=.35+.65*np.abs(norm@view);canvas=np.full((512,512,3),238,np.uint8)
   for j in np.argsort(depth):cv2.fillConvexPoly(canvas,polys[j],tuple(int(z) for z in np.array([180,180,180])*shade[j]),lineType=cv2.LINE_AA)
   target=folder/f'{k:03d}.png';Image.fromarray(canvas).save(target);manifest.append({'path':target.relative_to(ROOT).as_posix(),'work':f'model{model}','azimuth':az,'elevation':el,'source_mesh_sha256':sha(p),'sha256':sha(target),'normal_synthetic_reference':True})
  print('canonical rendered',model,72,flush=True)
 dump(ROOT/'source/render-manifest.json',{'records':manifest,'source_sha256':sha(Path(__file__)),'method':'Fixed orthographic software painter renderer, gray material and face shading; approximate references, not new real training photographs','uses_test_pose_or_defective_geometry':False})
if __name__=='__main__':main()
