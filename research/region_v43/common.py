from pathlib import Path
import os,sys,json,hashlib
ROOT=Path(__file__).resolve().parent;RESEARCH=ROOT.parent;PROJECT=RESEARCH.parent
os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',WANDB_MODE='disabled',DO_NOT_TRACK='1')
sys.path.insert(0,str(RESEARCH/'pose_v6/.deps'))
import numpy as np,torch,cv2
from PIL import Image
F=torch.nn.functional
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,d):Path(p).parent.mkdir(parents=True,exist_ok=True);Path(p).write_text(json.dumps(d,indent=2),encoding='utf-8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def setup(seed=4301):
 torch.set_num_threads(2);cv2.setNumThreads(1);torch.manual_seed(seed);np.random.seed(seed);torch.backends.cudnn.benchmark=False
def snap(m):return {k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
def tensor(a):return torch.from_numpy(np.asarray(a).copy()).permute(2,0,1)
