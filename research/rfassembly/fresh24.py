"""Acquire only preregistered Oxford archive frames via bounded byte ranges. Never use a credential or send data."""
from atlas24 import *
import acquire10 as client
import urllib.error
from concurrent.futures import ThreadPoolExecutor
OUT24=S24/'holdout'
FRESH24=OUT24/'received.json'
def remote24():
    out=[]
    for n,items in manifest24()['names']['audit'].items():
        assert set(items).isdisjoint(seq_stems(n))
        for k in items:
            for typ,ext in [('image','jpg'),('pose','txt'),('intrinsic','txt'),('mask','png')]:
                name=f'train/{n}/{typ}/{k}.{ext}'
                entry=ROWS[name]
                assert 1<entry['size']<6500000 and re.fullmatch('train/[0-9_]+/(image|mask|pose|intrinsic)/[0-9]+[.](jpg|png|txt)',name)
                assert 0<entry['compressed']<6500000
                out.append(entry)
    return out
def target24(rec):
    _,n,t,name=rec['name'].split('/')
    ext='.png'if t in ('image','mask')else'.txt'
    p=OUT24/n/t/(name.split('.')[0]+ext)
    assert p.resolve()==p and p.is_relative_to(OUT24)
    return p
def from_buffer24(raw,rec):
    assert valid(raw,rec)
    kind=rec['name'].split('/')[2]
    if kind in ('pose','intrinsic'):data=client.fmt10(raw,kind)
    else:
        flag=cv2.IMREAD_COLOR if kind=='image'else cv2.IMREAD_GRAYSCALE
        im=cv2.imdecode(np.frombuffer(raw,'u1'),flag|cv2.IMREAD_IGNORE_ORIENTATION)
        assert im.shape[:2]==(1440,1920)
        size=(EDGE24,EDGE24*3//4)
        a=cv2.resize(im,size,interpolation=cv2.INTER_AREA if kind=='image'else cv2.INTER_NEAREST_EXACT)
        ok,b=cv2.imencode('.png',a,[cv2.IMWRITE_PNG_COMPRESSION,1])
        assert ok
        data=b.tobytes()
    write24(target24(rec),data)
def download24():
    recs=remote24()
    assert len(recs)==460
    tasks=client.ranges10(recs)
    total=sum(b-a+1 for a,b,v in tasks)
    assert 0<total<320000000
    print(len(tasks),'public range reads',total,'bytes',flush=True)
    if 'get'not in sys.argv:return
    assert client.URL=='https://www.robots.ox.ac.uk/~victor/data/MobileBrick/MobileBrick_Mar23.zip'
    client.path10=target24;client.store_one=from_buffer24
    if FRESH24.exists():return verify_received24()
    count=client.fetch10(tasks[0])
    print('source validated',count,flush=True)
    with ThreadPoolExecutor(4)as pool:
        for i,m in enumerate(pool.map(client.fetch10,tasks[1:])):
            count+=m
            if i%40==39:print(count,'checked entries',flush=True)
    assert count==len(recs)
    raw={target24(r).relative_to(OUT24).as_posix():sha09(target24(r))for r in recs}
    frozen_file(FRESH24,dict(inputs=sha09(INPUT24),transfer=sha09(A/'fresh24.py'),host=client.URL,limit=total,files=raw))
    verify_received24()
def verify_received24():
    specs=read09(FRESH24)
    assert specs['inputs']==sha09(INPUT24)and specs['transfer']==sha09(A/'fresh24.py')
    entries={target24(r).relative_to(OUT24).as_posix():sha09(target24(r))for r in remote24()}
    assert entries==specs['files']and len(entries)==460
    print('fresh frames received and checked',len(entries)//4,flush=True)
if __name__=='__main__':
    try:download24()
    except (urllib.error.URLError,ConnectionError,TimeoutError) as e:
        print('public host unavailable',type(e).__name__,getattr(e,'code',None),type(getattr(e,'reason',None)).__name__);sys.exit(2)
