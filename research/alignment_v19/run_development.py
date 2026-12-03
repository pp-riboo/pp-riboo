"""Bounded current-task driver; stops after development locking, no background schedule."""
import sys,time,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def wait_file(p):
 start=time.monotonic()
 while not p.exists():
  if time.monotonic()-start>7200:raise RuntimeError('Required acquisition/preparation did not finish within2hours')
  time.sleep(5)
def run(name):
 print('Starting',name,flush=True);result=subprocess.run([sys.executable,str(ROOT/name)],cwd=ROOT.parent.parent);assert result.returncode==0,name+' failed'
def main():
 wait_file(ROOT/'results/development-preparation.json');run('train_detector.py');wait_file(ROOT/'source/templates-development.json');run('prepare_views.py');run('train_view.py');run('select_and_lock.py');print('Development pipeline completed and locked. External evaluation not run here.',flush=True)
if __name__=='__main__':main()
