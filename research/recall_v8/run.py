"""Project-only dependencies and version-preserving experiment entry point."""
import runpy,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
for p in [ROOT.parent/'pose_v6/.deps',ROOT/'.deps']:
    if p.is_dir():sys.path.insert(0,str(p))
allowed={'diagnose','train','predict','verify','write_report','release'}
if len(sys.argv)<2 or sys.argv[1] not in allowed:raise SystemExit('Usage: run.py {'+','.join(sorted(allowed))+'} [arguments]')
task=sys.argv[1];sys.argv=[str(ROOT/(task+'.py')),*sys.argv[2:]]
runpy.run_path(str(ROOT/(task+'.py')),run_name='__main__')
