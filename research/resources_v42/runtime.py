from pathlib import Path
import os,sys
ROOT=Path(__file__).resolve().parent
os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',WANDB_MODE='disabled',DO_NOT_TRACK='1',CUDA_VISIBLE_DEVICES='0',EGL_VISIBLE_DEVICES='0',MEGAPOSE_DATA_DIR=str(ROOT/'local_data'))
(ROOT/'local_data').mkdir(exist_ok=True)
sys.path[:0]=[str(ROOT/'deps'),str(ROOT/'vendor/megapose6d-master/src')]
sys.path.append(str(ROOT.parents[1]/'.venv/Lib/site-packages'))
if __name__=='__main__':
 from megapose.utils.load_model import load_named_model
 print('megapose_import_ok')
