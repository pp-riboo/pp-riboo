"""Isolated per-job process. No AWS access or image files."""
import contextlib,sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
def main():
    with contextlib.redirect_stdout(sys.stderr):
        from v6parts import Parts,fuse
        from shadow6 import check
        check()
        model=Parts(ROOT/'Core',ROOT/'portable')
        if sys.argv[1:]==['check']:
            if len(model.c.catalog())!=96:raise ValueError('catalog')
            return dict(ready=True)
        stage,v5=sys.argv[1:]
        if stage not in model.c.catalog() or v5 not in ('normal','retake'):raise ValueError('input')
        raw=sys.stdin.buffer.read(67108865)
        if not 0<len(raw)<=67108864:raise ValueError('size')
        result=model.inspect(raw,stage)
        return dict(verdict=fuse(v5,result),sites=len(result['sites']))
if __name__=='__main__':
    print(json.dumps(main(),allow_nan=False))
