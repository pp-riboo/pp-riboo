"""Current task only, ends after development locking; not a scheduled training job."""
import sys,time,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def wait(path):
 start=time.monotonic()
 while not path.exists():
  assert time.monotonic()-start<10800;time.sleep(5)
def run(name):
 print('Starting',name,flush=True);r=subprocess.run([sys.executable,str(ROOT/name)],cwd=ROOT.parent.parent);assert r.returncode==0,name+' failed'
if __name__=='__main__':
 wait(ROOT/'results/development-preparation.json');run('train_detector20.py');wait(ROOT/'source/templates-development.json');run('prepare_views20.py');run('train_view20.py');run('select20.py');print('Development complete; new test remains unopened.',flush=True)
