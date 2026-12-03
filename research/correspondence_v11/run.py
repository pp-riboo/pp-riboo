import sys,runpy
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'pose_v6/.deps'))
allowed={'prepare','train','diagnose','verify','predict','report','release'}
if len(sys.argv)<2 or sys.argv[1] not in allowed:raise SystemExit(str(sorted(allowed)))
task=sys.argv[1];sys.argv=[str(ROOT/(task+'.py')),*sys.argv[2:]]
runpy.run_path(str(ROOT/(task+'.py')),run_name='__main__')
