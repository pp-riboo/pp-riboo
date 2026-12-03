from utils21 import *
import subprocess
def main():
 for name in ['smooth_cache21.py','diagnose21.py','train21.py']:
  print('Running',name,flush=True);result=subprocess.run([sys.executable,str(ROOT/name)],cwd=R.parent)
  if result.returncode:raise SystemExit(result.returncode)
if __name__=='__main__':main()
