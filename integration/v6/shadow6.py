"""Run privately alongside a running campus R3/V5, never commit a verdict."""
import argparse,hashlib,json,os,time,io,sys
from pathlib import Path
from PIL import Image,ImageOps
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from v6parts import Parts,fuse
sys.path.insert(0,str(ROOT/'portable'))
import photo_client

def pre(raw):
    with Image.open(io.BytesIO(raw),formats=['PNG','JPEG']) as im:
        if im.width*im.height>20000000 or min(im.size)<128:raise ValueError('image')
        img=ImageOps.exif_transpose(im).convert('RGB')
        img.thumbnail((1080,1080),Image.Resampling.BILINEAR)
        img.info.clear()
        buf=io.BytesIO()
        img.save(buf,'JPEG',quality=94)
        return buf.getvalue()

def verdict(stage,r):
    if r.get('stage')!=stage or r.get('product')!='31146':return 'unavailable'
    if r.get('state')=='RETAKE':return 'retake'
    s=r.get('error_score')
    if (r.get('model')=='v5_binary-e25' and r.get('threshold')==.47 and type(s) in (float,int)
        and 0<=s<=1 and r.get('state')==('ERROR' if s>=.47 else 'NORMAL')):
        return r['state'].lower()
    return 'unavailable'

def shadow(engine,stage,data,ask=photo_client.request):
    if stage not in engine.c.catalog():raise ValueError('stage')
    t=time.monotonic()
    r=ask(stage,data)
    v=verdict(stage,r)
    t1=time.monotonic()
    parts=engine.inspect(data,stage)
    return dict(stage=stage,v5=v,v6=fuse(v,parts),v5_seconds=round(t1-t,2),
                extra_seconds=round(time.monotonic()-t1,2),**parts)

def check():
    for k,v in json.loads((ROOT/'files.json').read_text()).items():
        if hashlib.sha256((ROOT/k).read_bytes()).hexdigest()!=v:raise ValueError('file mismatch')

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--demo',type=Path)
    ap.add_argument('--photo',type=Path)
    ap.add_argument('--stage',default='truck-11')
    ap.add_argument('--check',action='store_true')
    a=ap.parse_args()
    check()
    if a.check:
        print('files OK')
        return
    if bool(a.demo)==bool(a.photo):ap.error('choose --demo or --photo')
    if not photo_client.ADDRESS.is_socket():raise RuntimeError('R3 socket unavailable')
    e=Parts(ROOT/'Core',ROOT/'portable')
    paths=([a.demo/q for q in ('01_11A/01_error_11.jpg','01_11A/02_recheck_11.jpg','02_11B/01_error_11b.jpg','02_11B/02_recheck_11b.jpg')] if a.demo else [a.photo])
    for i,p in enumerate(paths):
        print(json.dumps(dict(index=i+1,**shadow(e,'truck-11' if a.demo else a.stage,pre(p.read_bytes()))),allow_nan=False),flush=True)

if __name__=='__main__':
    try:main()
    except Exception as ex:
        sys.exit('Stopped: '+type(ex).__name__+' (check files, R3 socket, GPU and packages)')
