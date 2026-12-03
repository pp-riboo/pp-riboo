from utils25 import *
import subprocess
def main():
 for stage in ['prepare_regions25','train_regions25','prepare_poses25','train_poses25','freeze25','evaluate25','score25']:
  print('START',stage,flush=True)
  p=subprocess.Popen([sys.executable,str(ROOT/(stage+'.py'))],cwd=R.parent,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
  lines=[]
  for line in p.stdout:
   for key in ['USERPROFILE','USERNAME','COMPUTERNAME']:
    value=os.environ.get(key)
    if value:line=line.replace(value,'<local>')
   line=line.replace(str(R.parent),'<project>');lines.append(line);print(line,end='',flush=True)
  code=p.wait();(ROOT/'results'/(stage+'.log')).write_text(''.join(lines),encoding='utf-8')
  dump(ROOT/'results/run-status.json',{'last_stage':stage,'exit_code':code,'complete':stage=='score25' and code==0,'uploads':False})
  if code:raise SystemExit(code)
if __name__=='__main__':main()
