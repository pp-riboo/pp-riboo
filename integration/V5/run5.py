"""One CUDA process per job. No photos or raw exception text in logs."""
import contextlib,sys,json,hashlib,io
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
phase='runtime'
def check_runtime():
    if sys.version_info[:2]!=(3,9) or sys.prefix!=sys.base_prefix:
        raise RuntimeError('System Python 3.9 required')
    import os
    if os.environ.get('CONDA_PREFIX') or os.environ.get('VIRTUAL_ENV'):
        raise RuntimeError('Use system Python')
def counted(model,calls):
    e=model.engine
    def wrap(parent,attr,name):
        fn=getattr(parent,attr)
        def invoke(*args,**kw):
            global phase
            phase=name
            result=fn(*args,**kw)
            calls[name]+=1
            phase='pipeline'
            return result
        if hasattr(fn,'eval'):invoke.eval=fn.eval
        calls[name]=0
        setattr(parent,attr,invoke)
    for owner,key,tag in [(e.vision,'fields','camera'),(e.detect,'fields','field'),
                          (e.detect,'net','detector'),(e,'model','local'),(e,'extra','expert')]:
        wrap(owner,key,tag)
def main():
    global phase
    check_runtime()
    with contextlib.redirect_stdout(sys.stderr):
        phase='imports'
        import torch,cv2,numpy as np,scipy,PIL,safetensors
        from PIL import Image
        from parts5 import Parts,fuse
        from integrity import check
        phase='manifest'
        check()
        for name,expected in json.loads((ROOT/'models.json').read_text()).items():
            if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=expected:raise ValueError('graph digest')
        phase='cuda'
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise RuntimeError('CUDA BF16')
        phase='weights'
        model=Parts(ROOT/'Core',ROOT/'portable')
        calls={}
        counted(model,calls)
        phase='catalog'
        if len(model.c.catalog())!=96:raise ValueError('catalog')
        test=sys.argv[1:]==['check']
        if test:
            stage='truck-11'
            # Synthetic function test, never used for a user decision.
            im=np.full((384,384,3),225,np.uint8)
            im[150:234,40:344]=45
            im[168:216,78:310]=160
            im[174:210:12,84:300:12]=90
            buf=io.BytesIO()
            Image.fromarray(im).save(buf,'PNG')
            raw=buf.getvalue()
        else:
            stage,v5=sys.argv[1:]
            if stage not in model.c.catalog() or v5 not in ('normal','retake','error'):raise ValueError('input')
            raw=sys.stdin.buffer.read(67108865)
            if not 0<len(raw)<=67108864:raise ValueError('size')
        phase='pipeline'
        result=model.inspect(raw,stage)
        if test:
            if not calls['detector'] or not calls['field']:
                # Deliberately exercise the matching path even if the test image has no pose.
                with torch.inference_mode(),torch.jit.optimized_execution(False):
                    _,meta=model.c.canvas28(im)
                    model.c.matches(model.engine.detect,im,meta,np.ones((384,384),np.int32))
            torch.cuda.synchronize()
            return dict(ready=all(calls.values()),calls=calls,catalog=96,versions={
                m.__name__:m.__version__ for m in (torch,np,cv2,scipy,PIL,safetensors)})
        details=[dict(uid=str(q['part']),design=str(q['design']),basis=q['confirmed_by']) for q in result['sites']]
        return dict(verdict=fuse(v5,result),sites=len(details),details=details,calls=calls,views=result['views'])
if __name__=='__main__':
    try:
        result=main()
        print(json.dumps(result,allow_nan=False))
        if result.get('ready') is False:sys.exit(3)
    except Exception as exc:
        import re
        missing=getattr(exc,'name','') if isinstance(exc,ImportError) else ''
        if not missing or not re.fullmatch(r'[a-zA-Z0-9_.]+',missing):missing='none'
        print('V5_DIAG',phase,type(exc).__name__,missing,file=sys.stderr,flush=True)
        sys.exit(2)
