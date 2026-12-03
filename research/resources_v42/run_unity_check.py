from pathlib import Path
import subprocess,os,json,time
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parents[1]
log=ROOT/'unity-check.log';editor='Unity.exe'
start=time.monotonic();p=subprocess.run([editor,'-batchmode','-quit','-projectPath',str(PROJECT/'unity'),'-executeMethod','Yaneodo.Editor.ResourceComparison42.Run','-logFile',str(log)],cwd=PROJECT/'unity',creationflags=subprocess.CREATE_NO_WINDOW)
if log.exists():
 text=log.read_text(encoding='utf-8',errors='replace')
 for k in ['USERPROFILE','USERNAME','COMPUTERNAME']:
  if os.environ.get(k):text=text.replace(os.environ[k],'<local>')
 # Unity licensing/device diagnostics can contain machine identifiers. Keep
 # only our own smoke marker; the structured test report records the outcome.
 log.write_text('Unity batch exit '+str(p.returncode)+'\n'+('\n'.join(line for line in text.splitlines() if 'RESOURCE_COMPARISON42_OK' in line))+'\n',encoding='utf-8')
(ROOT/'unity-check.json').write_text(json.dumps(dict(exit_code=p.returncode,seconds=time.monotonic()-start,physical_ar_verified=False),indent=2));print('Unity check exit',p.returncode);raise SystemExit(p.returncode)
