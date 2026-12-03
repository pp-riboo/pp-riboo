from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'alignment_v25'))
from utils25 import *
V25=R/'alignment_v25'
ROOT=Path(__file__).resolve().parent
for name in ['source','results','cache']:(ROOT/name).mkdir(exist_ok=True)
