"""Offline entry point; dependencies and caches stay inside the project."""
import os, sys, runpy, warnings
from pathlib import Path
ROOT=Path(__file__).resolve().parent
os.environ.update(XFORMERS_DISABLED='1',HF_HUB_OFFLINE='1',WANDB_MODE='disabled',DO_NOT_TRACK='1')
warnings.filterwarnings('ignore',message='xFormers.*')
sys.path.insert(0,str(ROOT.parent/'pose_v6/.deps'))
sys.path.insert(0,str(ROOT/'vendor'))
allowed={'prepare','train','verify','predict','report','release','calibrate'}
if len(sys.argv)<2 or sys.argv[1] not in allowed:raise SystemExit('Usage: run.py '+str(sorted(allowed)))
task=sys.argv[1];sys.argv=[str(ROOT/(task+'.py')),*sys.argv[2:]]
runpy.run_path(str(ROOT/(task+'.py')),run_name='__main__')
