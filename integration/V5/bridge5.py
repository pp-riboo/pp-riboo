"""Extend the installed bridge at process startup. Retain its claim, lock and result protocol."""
import re,base64,importlib.util,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
OLD=Path.home()/'lego-ai/service/v5/aws-r3/bridge.py'

def local(raw,stage,v5,seconds):
    p=subprocess.run([sys.executable,'-I','-B',str(ROOT/'run5.py'),stage,v5],
        input=raw,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=seconds,cwd=ROOT)
    if p.returncode:
        for line in p.stderr.splitlines():
            if re.fullmatch(rb'V5_DIAG [a-z]+ [A-Za-z0-9_]+ [A-Za-z0-9_.]+',line):
                print('V5 child',line[:128].decode(),flush=True)
        print('V5 exit',p.returncode,flush=True)
        raise subprocess.CalledProcessError(p.returncode,'run5')
    return json.loads(p.stdout)

def extend(bridge,call=local):
    original=bridge.infer
    if bridge.cycle.__globals__.get('infer') is not original:
        raise RuntimeError('Unexpected bridge')
    def infer(job):
        start=time.monotonic()
        verdict=original(job)
        if verdict not in ('normal','retake','error'):
            print('V5 retained',verdict,flush=True)
            return verdict
        fallback='error' if verdict=='error' else 'retake'
        try:
            remaining=205-(time.monotonic()-start)
            if remaining<15:raise TimeoutError()
            result=call(base64.b64decode(job['image'],validate=True),job['step_id'],verdict,remaining)
            calls=result['calls']
            names=('camera','field','detector','local','expert')
            if not isinstance(calls,dict) or set(calls)!=set(names) or any(type(x)!=int or x<0 for x in calls.values()):
                raise ValueError('Invalid model counts')
            print('V5 calls',*(k+'='+str(calls[k]) for k in names),flush=True)
            n=result['sites']
            choice=result['verdict']
            if type(n)!=int or n<0 or choice not in ('normal','retake','error') or (choice=='error')!=(n>0 or verdict=='error') or (choice=='normal' and verdict!='normal'):
                raise ValueError('Invalid decision')
            if not all(calls.values()):
                print('V5 incomplete ->',fallback,flush=True)
                return fallback
            details=result['details']
            if not isinstance(details,list) or len(details)!=n:raise ValueError('site count')
            for d in details:
                if not isinstance(d,dict) or d.get('basis') not in ('neural','contrast','placement','orientation') or not all(isinstance(d.get(k),str) and re.fullmatch('[A-Za-z0-9_.-]{1,30}',d[k]) for k in ('uid','design')):
                    raise ValueError('site data')
            for d in details:print('V5 part',d['uid'],d['design'],d['basis'],flush=True)
            if verdict=='error' and not n:print('V5 classifier-only alert; no confirmed location',flush=True)
            print('V5 completed',verdict,'->',choice,'sites',n,'seconds',round(time.monotonic()-start,1),flush=True)
            return choice
        except (ValueError,KeyError,TypeError,OSError,subprocess.SubprocessError) as exc:
            print('V5 fallback ->',fallback,type(exc).__name__,flush=True)
            return fallback
    bridge.infer=infer

def load(path=OLD):
    spec=importlib.util.spec_from_file_location('original_riboo_bridge',path)
    bridge=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bridge)
    extend(bridge)
    return bridge

if __name__=='__main__':
    if sys.argv[1:]==['verify']:
        load().check()
    elif sys.argv[1:]==['run']:
        load().main()
    else:raise SystemExit('verify or run')
