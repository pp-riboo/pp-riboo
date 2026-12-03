from utils26 import *
import subprocess

def main():
 stages=sys.argv[1:] or ['train26','controlled26']
 for stage in stages:
  assert stage.replace('_','').isalnum();print('START',stage,flush=True)
  proc=subprocess.Popen([sys.executable,str(ROOT/(stage+'.py'))],cwd=R.parent,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
  with (ROOT/'results'/(stage+'.log')).open('w',encoding='utf-8') as log:
   for line in proc.stdout:
    for key in ['USERPROFILE','USERNAME','COMPUTERNAME']:
     value=os.environ.get(key)
     if value:line=line.replace(value,'<local>')
    line=line.replace(str(R.parent),'<project>');log.write(line);log.flush();print(line,end='',flush=True)
  code=proc.wait();dump(ROOT/'results/run-status.json',{'last_stage':stage,'exit_code':code,'requested_stages_complete':stage==stages[-1] and code==0,'uploads':False})
  if code:raise SystemExit(code)
if __name__=='__main__':main()
