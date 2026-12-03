from utils21 import *
import subprocess
def main():
 assert (ROOT/'results/test-complete.json').exists()
 for name in ['score21.py','diagnose_final21.py','verify21.py','report21.py','package21.py','release_check21.py']:
  print('Running',name,flush=True);result=subprocess.run([sys.executable,str(ROOT/name)],cwd=R.parent)
  if result.returncode:raise SystemExit(result.returncode)
if __name__=='__main__':main()
