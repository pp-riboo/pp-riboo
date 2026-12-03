from utils_r1 import *
import subprocess

def main():
 for stage in ['freeze_r1','evaluate_r1','score_r1','verify_r1']:
  print('START',stage,flush=True);p=subprocess.Popen([sys.executable,str(ROOT/(stage+'.py'))],cwd=R.parent,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
  with (ROOT/'results'/(stage+'.log')).open('w',encoding='utf-8') as log:
   for line in p.stdout:
    for key in ['USERPROFILE','USERNAME','COMPUTERNAME']:
     value=os.environ.get(key)
     if value:line=line.replace(value,'<local>')
    line=line.replace(str(R.parent),'<project>');log.write(line);log.flush();print(line,end='',flush=True)
  code=p.wait();dump(ROOT/'results/run-status.json',{'last_stage':stage,'exit_code':code,'complete':stage=='verify_r1' and code==0,'uploads':False})
  if code:raise SystemExit(code)
if __name__=='__main__':main()
