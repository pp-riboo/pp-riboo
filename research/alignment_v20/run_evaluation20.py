"""Bounded current-task continuation after locked development, no repeated tuning."""
from pathlib import Path
import sys,time,subprocess
ROOT=Path(__file__).resolve().parent
def wait(p):
 start=time.monotonic()
 while not p.exists():
  assert time.monotonic()-start<14400;time.sleep(5)
def run(name):
 print('Starting',name,flush=True);result=subprocess.run([sys.executable,str(ROOT/name)],cwd=ROOT.parent.parent);assert result.returncode==0,name+' failed'
if __name__=='__main__':
 for name in ['results/selection-before-external.json','source/acquisition.json','source/templates-external.json']:wait(ROOT/name)
 for name in ['development_check20.py','audit20.py','evaluate20.py','score20.py','verify20.py','smoke20.py']:run(name)
 print('Frozen comparison and verification completed.',flush=True)
