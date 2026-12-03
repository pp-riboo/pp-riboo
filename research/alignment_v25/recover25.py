"""Continue frozen v25 with a recorded tensor-lifetime-only runtime overlay."""
from utils25 import *
from runtime25 import check_runtime
import subprocess

def main():
 check_runtime()
 for name,args in [('evaluate25',[str(ROOT/'runtime25.py'),'evaluate']),('score25',[str(ROOT/'score25.py')]),('verify25',[str(ROOT/'verify25.py')])]:
  print('START',name,flush=True);p=subprocess.Popen([sys.executable,*args],cwd=R.parent,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace');lines=[]
  for line in p.stdout:
   for key in ['USERPROFILE','USERNAME','COMPUTERNAME']:
    value=os.environ.get(key)
    if value:line=line.replace(value,'<local>')
   line=line.replace(str(R.parent),'<project>');lines.append(line);print(line,end='',flush=True)
  code=p.wait();(ROOT/'results'/(name+'-runtime.log')).write_text(''.join(lines),encoding='utf-8');dump(ROOT/'results/run-status.json',{'last_stage':name,'exit_code':code,'complete':name=='verify25' and code==0,'memory_cleanup_overlay':True,'uploads':False})
  if code:raise SystemExit(code)
 check_runtime();dump(ROOT/'results/runtime-verification.json',{'passed':True,'runtime_frozen_sha256':sha(ROOT/'results/runtime-frozen.json'),'original_frozen_sha256':sha(ROOT/'results/frozen.json'),'weights_or_thresholds_changed':False,'renderer_math_changed':False,'all_predictions_regenerated_before_scoring':True})

if __name__=='__main__':main()
