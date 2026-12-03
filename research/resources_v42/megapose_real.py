"""Frozen real-photo inference. Never reads PIXIE pose/state answers."""
import runtime
from runtime import ROOT
import json,time,hashlib,multiprocessing
import numpy as np,torch,pandas as pd
from PIL import Image
from megapose.datasets.object_dataset import RigidObject,RigidObjectDataset
from megapose.inference.utils import load_pose_models
from megapose.inference.pose_estimator import PoseEstimator
from megapose.inference.types import ObservationTensor
from megapose.utils.tensor_collection import PandasTensorCollection
from megapose.panda3d_renderer.panda3d_scene_renderer import Panda3dSceneRenderer
from megapose.panda3d_renderer.types import Panda3dCameraData,Panda3dObjectData,Panda3dLightData
from megapose.lib3d.transform import Transform
def main():
 torch.set_num_threads(2);torch.manual_seed(42);np.random.seed(42)
 assert not (ROOT/'pose-frozen.json').exists()
 cases=json.loads((ROOT/'baseline-pose.json').read_text())['rows']
 ds=RigidObjectDataset([RigidObject(k,ROOT.parent/f'external_v18/public/pixie/dataset/{k}/{k}.obj',mesh_units='m') for k in sorted({r['model'] for r in cases})])
 c,r,db=load_pose_models('coarse-rgb-906902141','refiner-rgb-653307694',ds,True,dict(n_workers=1,preload_cache=False),ROOT/'models')
 model=PoseEstimator(r,c,bsz_images=16).cuda().eval();renderer=Panda3dSceneRenderer(ds);results=[]
 try:
  for case in cases:
   rgb=np.array(Image.open(ROOT/case['image']).convert('RGB'));h,w=rgb.shape[:2];K=np.array(case['intrinsic'])
   detection=PandasTensorCollection(infos=pd.DataFrame([dict(label=case['model'],batch_im_id=0,instance_id=0,score=1.)]),bboxes=torch.tensor([case['bbox']],dtype=torch.float32)).cuda()
   obs=ObservationTensor.from_numpy(rgb,None,K).cuda();start=time.monotonic()
   output,_=model.run_inference_pipeline(obs,detection,n_refiner_iterations=5,n_pose_hypotheses=1)
   T=output.poses[0].cpu().numpy();elapsed=time.monotonic()-start
   frame=renderer.render_scene([Panda3dObjectData(case['model'],TWO=Transform(T))],[Panda3dCameraData(K,(h,w))],[Panda3dLightData('ambient',color=(1,1,1,1))],render_depth=True,copy_arrays=True)[0]
   mask=(frame.depth[:,:,0]>0) if frame.depth.ndim==3 else (frame.depth>0)
   composite=rgb.copy();composite[mask]=(rgb[mask]*.5+frame.rgb[mask]*.5).astype('uint8')
   folder=ROOT/'pose-previews';folder.mkdir(exist_ok=True);Image.fromarray(composite).save(folder/(case['id']+'.png'))
   row=dict(case,megapose_pose=T.tolist(),megapose_seconds=elapsed,can_advance=False,physical_ar_verified=False)
   results.append(row);(ROOT/'megapose-real.json').write_text(json.dumps(dict(rows=results),indent=2));print('megapose real',len(results),case['id'],round(elapsed,2),flush=True)
 finally:model.coarse_model.renderer.stop()
 files=['pose-protocol.json','baseline-pose.json','megapose-real.json','megapose_real.py','baseline_pose.py']
 hashes={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files}
 for p in (ROOT/'models').glob('*/*'):hashes[p.relative_to(ROOT).as_posix()]=hashlib.sha256(p.read_bytes()).hexdigest()
 (ROOT/'pose-frozen.json').write_text(json.dumps(dict(files=hashes,gt_pose_read=False,test_tuning=False,app_applied=False),indent=2))
if __name__=='__main__':
 try:main()
 finally:
  for child in multiprocessing.active_children():child.terminate();child.join(timeout=5)
