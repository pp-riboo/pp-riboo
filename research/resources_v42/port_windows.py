"""Documented inference-only port in vendored copy; never changes app or GPU env."""
from pathlib import Path
import json,hashlib,re
ROOT=Path(__file__).resolve().parent;SRC=ROOT/'vendor/megapose6d-master/src/megapose'
changes=[]
def edit(name,fn):
 p=SRC/name;old=p.read_text();new=fn(old)
 if old!=new:
  p.write_text(new);changes.append(dict(path=name,before=hashlib.sha256(old.encode()).hexdigest(),after=hashlib.sha256(new.encode()).hexdigest()))
edit('config.py',lambda x:x.replace('import os','import os\nimport sys',1).replace('Path(os.environ["HOME"]) / BLENDER_VERSION','PROJECT_ROOT / BLENDER_VERSION').replace('Path(os.environ["CONDA_PREFIX"]) / "bin/python"','Path(sys.executable)'))
edit('utils/random.py',lambda x:x.replace('import pinocchio as pin','').replace('    pin.seed(seed)\n',''))
edit('training/training_config.py',lambda x:x.replace('hardware: HardwareConfig = HardwareConfig()', 'hardware: HardwareConfig = field(default_factory=HardwareConfig)'))
edit('inference/utils.py',lambda x:x.replace('from megapose.datasets.datasets_cfg import make_object_dataset\n',''))
edit('utils/load_model.py',lambda x:re.sub(r'^from megapose.inference.icp_refiner import ICPRefiner\n','',x,flags=re.M) if re.search(r'^\s+from megapose.inference.icp_refiner import ICPRefiner',x,re.M) else x.replace('from megapose.inference.icp_refiner import ICPRefiner\n','').replace('        depth_refiner = ICPRefiner(', '        from megapose.inference.icp_refiner import ICPRefiner\n        depth_refiner = ICPRefiner('))
edit('utils/load_model.py',lambda x:re.sub(r'^ +from megapose.inference.icp_refiner import ICPRefiner', '        from megapose.inference.icp_refiner import ICPRefiner',x,flags=re.M))
edit('inference/utils.py',lambda x:x.replace('yaml.load((run_dir / "config.yaml").read_text(), Loader=yaml.UnsafeLoader)','yaml.safe_load((run_dir / "config.yaml").read_text())').replace('yaml.load(Path(path).read_text(), Loader=yaml.UnsafeLoader)','yaml.safe_load(Path(path).read_text())').replace('torch.load(run_dir / "checkpoint.pth.tar")','torch.load(run_dir / "checkpoint.pth.tar", weights_only=True, map_location="cpu")'))
body='''
# Local Windows inference port: exact SE(3) algebra via NumPy/SciPy.
import numpy as np
import torch
from scipy.spatial.transform import Rotation
def array(x):
    return x.detach().cpu().numpy() if isinstance(x,torch.Tensor) else np.asarray(x)
class Quaternion:
    def __init__(self,R):self.R=R
    def coeffs(self):return Rotation.from_matrix(self.R).as_quat()
    def matrix(self):return self.R.copy()
class Transform:
    def __init__(self,*args):
        if len(args)==1:
            self._matrix=array(args[0]).astype(float).copy()
            if self._matrix.shape!=(4,4):raise ValueError('Expected 4x4')
        elif len(args)==2:
            r,t=map(array,args);r=Rotation.from_quat(r.reshape(4)).as_matrix() if r.size==4 else r.reshape(3,3)
            self._matrix=np.eye(4);self._matrix[:3,:3]=r;self._matrix[:3,3]=t.reshape(3)
        else:raise ValueError('Expected matrix or rotation and translation')
    def __mul__(self,other):return Transform(self._matrix@other._matrix)
    def inverse(self):
        r=self._matrix[:3,:3];return Transform(r.T,-r.T@self.translation)
    def toHomogeneousMatrix(self):return self._matrix.copy()
    @property
    def translation(self):return self._matrix[:3,3].copy()
    @property
    def quaternion(self):return Quaternion(self._matrix[:3,:3])
    @property
    def matrix(self):return self._matrix.copy()
'''
edit('lib3d/transform.py',lambda x:x[:x.index('# Standard Library')]+body if '# Standard Library' in x else x)
for p in SRC.rglob('*.py'):
    if 'np.float_' in p.read_text():edit(p.relative_to(SRC).as_posix(),lambda x:x.replace('np.float_','np.float64'))
edit('panda3d_renderer/utils.py',lambda x:x.replace('.tostring()', '.tobytes()'))
edit('panda3d_renderer/panda3d_scene_renderer.py',lambda x:x.replace('load_model(str(asset.mesh_path), noCache=True)','load_model(p3d.core.Filename.from_os_specific(str(asset.mesh_path)), noCache=True)'))
edit('panda3d_renderer/panda3d_scene_renderer.py',lambda x:x.replace('framebuffer-multisample 1','framebuffer-multisample 0').replace('multisamples 4','multisamples 0'))
edit('panda3d_renderer/types.py',lambda x:x.replace('frame_buffer_props = p3d.core.FrameBufferProperties.getDefault()', 'frame_buffer_props = p3d.core.FrameBufferProperties()\n        frame_buffer_props.setRgbColor(True)\n        frame_buffer_props.setRgbaBits(8, 8, 8, 0)\n        frame_buffer_props.setDepthBits(24)\n        frame_buffer_props.setBackBuffers(0)'))
edit('lib3d/multiview.py',lambda x:x.replace('ref.setPos(*tWR[:3])','ref.setPos(*tWR[:3].reshape(3).tolist())'))
out=ROOT/'sources/windows-port.json'
prior=json.loads(out.read_text())['changes'] if out.exists() else []
out.write_text(json.dumps(dict(scope='inference_only',changes=prior+changes,upstream_training_reproducibility_claimed=False),indent=2))
