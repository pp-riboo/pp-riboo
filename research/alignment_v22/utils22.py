from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'alignment_v21'))
from utils21 import *
ROOT=Path(__file__).resolve().parent
V21=ROOT.parent/'alignment_v21';V20=ROOT.parent/'alignment_v20'
for folder in ['source','results','cache','previews','weights','vendor']:(ROOT/folder).mkdir(exist_ok=True)
