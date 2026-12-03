"""Frozen app registration on real PIXIE photos; no evaluation annotations."""
from pathlib import Path
import sys,os,json,time,hashlib
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parents[1]
sys.path.insert(0,str(ROOT.parent/'alignment_v26r1'))
import recovery_r1 as old
import numpy as np,torch,cv2
from PIL import Image
def main():
 old.setup();pipeline=old.Recovery();lock=old.read(old.ROOT/'results/frozen.json')
 assert old.sha(old.V26/'results/frozen.json')==lock['parent_frozen_sha256']
 for n,h in lock['sources'].items():assert old.sha(old.ROOT/n)==h
 import render20
 # Reuse mesh-only template renderer already used by the app.
 sys.path.append(str(ROOT/'deps'));import trimesh
 protocol=json.loads((ROOT/'pose-protocol.json').read_text());rows=[];banks={}
 for case in protocol['cases']:
  model=case['model'];source=ROOT.parent/'external_v18'/case['source']
  assert hashlib.sha256(source.read_bytes()).hexdigest()==case['sha256']
  if model not in banks:
   obj=ROOT.parent/f'external_v18/public/pixie/dataset/{model}/{model}.obj'
   mesh=trimesh.load(obj,force='mesh',process=False);dest=ROOT/'cache'/model;dest.mkdir(parents=True,exist_ok=True);ply=dest/'model.ply';mesh.export(ply)
   previous=render20.ROOT
   try:render20.ROOT=ROOT;refs=render20.templates(render20.read_mesh(ply),dest/'templates')
   finally:render20.ROOT=previous
   refs=[{**t,'path':str(ROOT/t['path'])} for t in refs];banks[model]=(ply,refs,mesh.bounds.mean(0),np.linalg.norm(mesh.extents))
  ply,refs,center,diameter=banks[model]
  photo=np.array(Image.open(source).convert('RGB'));h,w=photo.shape[:2]
  scale=640/max(w,h);size=(round(w*scale),round(h*scale));K=np.array(json.loads((ROOT/'sources'/f'{model}-calibration.json').read_text())['intrinsics_mtx'])
  dist=np.array(json.loads((ROOT/'sources'/f'{model}-calibration.json').read_text())['dist_coeffs']);photo=cv2.undistort(photo,K,dist)
  K[0]*=size[0]/w;K[1]*=size[1]/h;photo=cv2.resize(photo,size)
  path=ROOT/'cache'/f'{case["id"]}.png';Image.fromarray(photo).save(path)
  with torch.inference_mode():
   mask=pipeline.base.old.detector(old.tensor(cv2.resize(photo,(320,320)))[None].cuda().float()).sigmoid()[0,0].cpu().numpy()>.4
  ys,xs=np.where(mask);bbox=[float(xs.min()/320*size[0]),float(ys.min()/320*size[1]),float((xs.max()+1)/320*size[0]),float((ys.max()+1)/320*size[1])] if len(xs) else [0,0,*size]
  start=time.monotonic();raw=pipeline.predict(path,model,ply,refs);chosen=old.decide24(raw,lock['policy']);fit=chosen['registration'];T=None
  if fit.get('accepted'):
   R=np.array(fit['rotation_world_to_camera']);t=np.array(fit['translation'])*diameter-R@center;T=np.eye(4);T[:3,:3]=R;T[:3,3]=t;T=T.tolist()
  row=dict(case,image=path.relative_to(ROOT).as_posix(),mesh=ply.relative_to(ROOT).as_posix(),intrinsic=K.tolist(),bbox=bbox,center=center.tolist(),diameter=float(diameter),baseline_pose=T,baseline_accepted=bool(fit.get('accepted')),baseline_seconds=time.monotonic()-start,reason=fit.get('reason'),source_dimensions=[w,h])
  rows.append(row);(ROOT/'baseline-pose.json').write_text(json.dumps(dict(rows=rows,protocol_sha256=hashlib.sha256((ROOT/'pose-protocol.json').read_bytes()).hexdigest()),indent=2));print('baseline',len(rows),case['id'],row['baseline_accepted'],flush=True)
if __name__=='__main__':main()
