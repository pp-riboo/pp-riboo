"""Local inference smoke only; generated renderer fixture is not real-photo accuracy."""
import runtime
from runtime import ROOT
import sys,json,time,hashlib
import numpy as np,torch,pandas as pd
from PIL import Image
sys.path.insert(0,str(ROOT.parent/'photo_v38'))
from registry import export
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
 mesh,digest=export('car-step-21',ROOT/'cache/models')
 ds=RigidObjectDataset([RigidObject('car',mesh,mesh_units='m')])
 c,r,db=load_pose_models('coarse-rgb-906902141','refiner-rgb-653307694',ds,True,dict(n_workers=1,preload_cache=False),ROOT/'models')
 model=PoseEstimator(r,c,bsz_images=16).cuda().eval()
 print('GPU_models_loaded',flush=True)
 import trimesh
 m=trimesh.load(mesh,process=False);center=m.bounds.mean(0);diameter=np.linalg.norm(m.extents)
 T=np.eye(4);T[:3,3]=-center+np.array([0,0,diameter*2])
 K=np.array([[600,0,320],[0,600,240],[0,0,1]],dtype=float)
 renderer=Panda3dSceneRenderer(ds)
 frame=renderer.render_scene([Panda3dObjectData('car',TWO=Transform(T))],[Panda3dCameraData(K,(480,640))],[Panda3dLightData('ambient',color=(1,1,1,1))],render_depth=True,copy_arrays=True)[0]
 Image.fromarray(frame.rgb).save(ROOT/'sources/megapose-render-smoke.png')
 assert np.count_nonzero(frame.rgb)>100,'empty renderer'
 # Full frame is a predetermined smoke bbox; not a ground-truth object crop.
 det=PandasTensorCollection(infos=pd.DataFrame([dict(label='car',batch_im_id=0,instance_id=0,score=1.)]),bboxes=torch.tensor([[0,0,640,480]],dtype=torch.float32)).cuda()
 obs=ObservationTensor.from_numpy(frame.rgb,None,K).cuda();start=time.monotonic()
 out,extra=model.run_inference_pipeline(obs,det,n_refiner_iterations=5,n_pose_hypotheses=1)
 result=dict(scope='renderer_smoke_only',physical_ar_verified=False,real_photo=False,pose=out.poses[0].cpu().tolist(),gt_pose=T.tolist(),seconds=time.monotonic()-start)
 (ROOT/'sources/megapose-smoke.json').write_text(json.dumps(result,indent=2));print('GPU_inference_completed',result['seconds'],flush=True)
 model.coarse_model.renderer.stop()
if __name__=='__main__':
 try:main()
 finally:
  import multiprocessing
  for p in multiprocessing.active_children():p.terminate();p.join(timeout=5)
