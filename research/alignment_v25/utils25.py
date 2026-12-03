from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'alignment_v24'))
from utils24 import *
V24=R/'alignment_v24'
ROOT=Path(__file__).resolve().parent
for name in ['source','results','cache','previews']:(ROOT/name).mkdir(exist_ok=True)
