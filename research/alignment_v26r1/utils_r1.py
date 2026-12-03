from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'alignment_v26'))
from utils26 import *
V26=R/'alignment_v26'
ROOT=Path(__file__).resolve().parent
for name in ['results','cache']:(ROOT/name).mkdir(exist_ok=True)
