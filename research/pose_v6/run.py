"""Use project-local compatible optional dependencies before importing NumPy/OpenCV."""
import runpy,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'.deps'))
allowed={'predict','verify','selftest','alignment_preview','write_report','release','train'}
if len(sys.argv)<2 or sys.argv[1] not in allowed:raise SystemExit('Usage: run.py {'+','.join(sorted(allowed))+'} [arguments]')
task=sys.argv[1];sys.argv=[str(ROOT/(task+'.py')),*sys.argv[2:]]
runpy.run_path(str(ROOT/(task+'.py')),run_name='__main__')
