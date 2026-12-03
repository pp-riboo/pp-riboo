from utils22 import *
import subprocess
def main():
 assert (ROOT/'results/test-complete.json').exists()
 for name in ['score22.py','diagnose22.py','verify22.py','report22.py','package22.py','release_check22.py']:
  print('Running',name,flush=True);result=subprocess.run([sys.executable,str(ROOT/name)],cwd=R.parent)
  if result.returncode:raise SystemExit(result.returncode)
if __name__=='__main__':main()
