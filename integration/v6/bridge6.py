"""Extend the installed bridge at process startup. Retain its claim, lock and result protocol."""
import base64,importlib.util,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
OLD=Path.home()/'lego-ai/service/v5/aws-r3/bridge.py'

def local(raw,stage,v5,seconds):
    p=subprocess.run([str(ROOT/'.venv39/bin/python'),'-I','-B',str(ROOT/'run6.py'),stage,v5],
        input=raw,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,timeout=seconds,check=True,cwd=ROOT)
    return json.loads(p.stdout)

def extend(bridge,call=local):
    original=bridge.infer
    if bridge.cycle.__globals__.get('infer') is not original:
        raise RuntimeError('Unexpected bridge')
    def infer(job):
        start=time.monotonic()
        verdict=original(job)
        if verdict not in ('normal','retake'):
            print('V6 retained',verdict,flush=True)
            return verdict
        try:
            remaining=205-(time.monotonic()-start)
            if remaining<15:raise TimeoutError()
            result=call(base64.b64decode(job['image'],validate=True),job['step_id'],verdict,remaining)
            n=result['sites']
            choice=result['verdict']
            if type(n)!=int or n<0 or choice not in ('normal','retake','error') or (choice=='error')!=(n>0) or (choice=='normal' and verdict!='normal'):
                raise ValueError('Invalid decision')
            print('V6 completed',verdict,'->',choice,'sites',n,'seconds',round(time.monotonic()-start,1),flush=True)
            return choice
        except (ValueError,KeyError,TypeError,OSError,subprocess.SubprocessError) as exc:
            print('V6 fallback',type(exc).__name__,flush=True)
            return verdict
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
