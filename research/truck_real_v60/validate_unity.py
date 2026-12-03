"""Batch render/contract verification; excludes physical AR validation."""
import os,re,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
folder=ROOT/'research/truck_real_v60/private';log=folder/'unity-check.log'
editor=os.environ.get('UNITY_EXE','Unity.exe')
try:
    result=subprocess.run([editor,'-batchmode','-quit','-projectPath',str(ROOT/'unity'),'-executeMethod','Yaneodo.Editor.TruckReview60Smoke.Run','-logFile',str(log)],cwd=ROOT,creationflags=subprocess.CREATE_NO_WINDOW)
finally:
    if log.exists():
        text=log.read_text(encoding='utf-8',errors='replace')
        text=re.sub(r'(?i)[a-z]:[\\/]+Users[\\/]+[^\\/\s"<>]+','<profile>',text)
        for key in ('USERNAME','COMPUTERNAME'):
            value=os.environ.get(key,'')
            if len(value)>1:text=text.replace(value,'<local>')
        text=re.sub(r'(?im)^.*(?:session id|machine id|token|entitlement|correlation id|serial number).*$','[local runtime detail]',text)
        log.write_text(text,encoding='utf-8')
print({'exit_code':result.returncode,'render_and_contract_passed':'TRUCK_REVIEW60_3D_AR_CONTRACT_OK' in text,'physical_ar_verified':False})
raise SystemExit(result.returncode)
