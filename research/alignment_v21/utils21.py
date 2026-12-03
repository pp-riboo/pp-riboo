from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'alignment_v20'))
from utils20 import *
ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'alignment_v20'
for folder in ['source','results','cache','previews']:(ROOT/folder).mkdir(exist_ok=True)
