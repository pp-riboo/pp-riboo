from utils22 import *
import subprocess
def main():
 for name in ['train_verifier22.py','train_rank22.py']:
  print('Training',name,flush=True);run=subprocess.run([sys.executable,str(ROOT/name)],cwd=R.parent)
  if run.returncode:raise SystemExit(run.returncode)
if __name__=='__main__':main()
