from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'alignment_v23'))
from utils23 import *
V23=Path(__file__).resolve().parent.parent/'alignment_v23'
ROOT=Path(__file__).resolve().parent
for name in ['source','results','cache','previews','synthetic']:(ROOT/name).mkdir(exist_ok=True)
