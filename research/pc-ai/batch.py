"""Run the released Windows policy. CSV input with stage,image and optional mode,previous."""
import io, os,sys,csv,time,json,argparse
from pathlib import Path
from PIL import Image, ImageOps
def setup(core):
    os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',WANDB_MODE='disabled')
    sys.path.insert(0,str(Path(core).resolve()))
    import core92 as c
    return c

def evaluate(c,e,stage,raw,mode='first',previous=''):
    signals={}
    original=c.runone
    def tap(*args,**kw):
        y=original(*args,**kw)
        m=y.final['all']
        signals.update(pre_guard_score=float(m['confidence'][0,0]),pose_support=float(m['pose'][0]))
        return y
    c.runone=tap
    try:
        start=time.perf_counter()
        a=c.analyze(e,raw,stage,mode,previous)
        return {**{k:a[k] for k in ('stage','state','slot','design','part','support','expected','x','y')},**signals,'ms':round(1000*(time.perf_counter()-start),2)}
    finally:c.runone=original

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('core');p.add_argument('csv');p.add_argument('output')
    p.add_argument('--portable',action='store_true')
    a=p.parse_args()
    c=setup(a.core)
    if a.portable:
        sys.path.insert(0,str(Path(__file__).resolve().parent))
        import raster
        c.worker23=lambda:raster
        c.triangles35=raster.peel
    e=c.boot()
    with open(a.csv,encoding='utf-8-sig') as f,open(a.output,'x',encoding='utf8') as out:
        for j,r in enumerate(csv.DictReader(f)):
            with Image.open(Path(a.csv).parent/r['image']) as im:
                x=ImageOps.exif_transpose(im).convert('RGB')
                x.thumbnail((1280,1280));x.info.clear()
                b=io.BytesIO();x.save(b,format='PNG')
            q=evaluate(c,e,r['stage'],b.getvalue(),r.get('mode') or 'first',r.get('previous') or '')
            print(json.dumps(dict(index=j,**q)),file=out,flush=True)
