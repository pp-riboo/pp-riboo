"""Previously unrequested views of the audit assemblies. Query only the official Oxford archive. No personal photos."""
from source10 import *
from concurrent.futures import ThreadPoolExecutor
import acquire10 as public36
import io,sys,urllib.error
from PIL import Image
S36=P/'v36'
RESERVE36=S36/'selection.json'
STORE36=S36/'public'
IMAGES36=STORE36/'photos.json'
SCORE36=STORE36/'score-files.json'
FINAL36=S36/'forecasts.json'
def plan36():
    old=P/'v24/inputs.json'
    a=read09(old)
    b=want();chosen={};exclude=0
    assert a['index']==sha09(IDX)
    for n,sub in a['names']['audit'].items():
        assert role(n)=='audit'
        previous=set(seq_stems(n)+b[n]+sub)
        frames=[Path(x).stem for x in ROWS if x.startswith('train/'+n+'/image/')and x.endswith('.jpg')]
        available=sorted(t for t in frames if t not in previous)
        assert not set(available)&previous
        if available:chosen[n]=available
        exclude+=len(set(frames)&previous)
    exposures=sum(map(len,chosen.values()))
    assert exposures==114 and len(chosen)==10
    return dict(index=sha09(IDX),source=sha09(old),program=sha09(A/'collect36.py'),names=chosen,exposures=exposures,already=exclude,
           task='New RGB of previously studied held-out constituent groups. Score assembly selection, camera and projected parts. A smaller component compared to its later combined object measures group absence, never a physically verified individual missing brick.',
           use='Research comparison only. These frames and user images never enter training or calibration. Obtain camera answers only after predictions. No redistribution. Downsample pixels without EXIF. Separate survey of held-out sets from published train collection.')
def place36(row):
    d,n,k,t=row['name'].split('/')
    assert d=='train'and role(n)=='audit'and k in ['image','mask','pose','intrinsic']
    frame=Path(t).stem
    assert re.fullmatch('[0-9]+',frame)and re.fullmatch('[0-9_]+',n)
    p=STORE36/n/k/(frame+('.png'if k in ('image','mask')else'.txt'))
    assert p.resolve()==p and p.is_relative_to(STORE36)
    return p
def save_public36(data,row):
    assert valid(data,row)
    f=place36(row);f.parent.mkdir(exist_ok=True,parents=True)
    typ=f.parent.name
    if typ in ['pose','intrinsic']:
        a=np.loadtxt(io.BytesIO(data))
        assert a.shape==((4,4)if typ=='pose'else(3,3))and np.isfinite(a).all()
        out=io.BytesIO();np.savetxt(out,a,fmt='%.17g');packet=out.getvalue()
    else:
        im=cv2.imdecode(np.frombuffer(data,'u1'),(cv2.IMREAD_COLOR if typ=='image'else cv2.IMREAD_GRAYSCALE)|cv2.IMREAD_IGNORE_ORIENTATION)
        assert im.shape[:2]==(1440,1920)
        resized=cv2.resize(im,(768,576),interpolation=cv2.INTER_AREA if typ=='image'else cv2.INTER_NEAREST_EXACT)
        ok,raw=cv2.imencode('.png',resized,[cv2.IMWRITE_PNG_COMPRESSION,1]);assert ok
        packet=raw.tobytes()
    if not f.exists():
        with f.open('xb')as io_:io_.write(packet)
    assert sha09(f)==hashlib.sha256(packet).hexdigest()
def paths36(plan,truth):
    if truth:assert FINAL36.is_file()
    fields=['pose','intrinsic','mask']if truth else['image']
    suffix={'pose':'txt','intrinsic':'txt','image':'jpg','mask':'png'}
    rows=[ROWS['train/'+n+'/'+field+'/'+frame+'.'+suffix[field]]for n,frames in plan['names'].items()for frame in frames for field in fields]
    assert len(rows)==plan['exposures']*len(fields)
    assert all(0<r['compressed']<6500000 and 0<r['size']<6500000 for r in rows)
    assert public36.URL=='https://www.robots.ox.ac.uk/~victor/data/MobileBrick/MobileBrick_Mar23.zip'
    tasks=public36.ranges10(rows)
    size=sum(b-a+1 for a,b,x in tasks)
    assert size<250000000
    print('Oxford ranges',len(rows),'files',len(tasks),'requests',size,'bytes',flush=True)
    return rows,tasks
def collect36(truth=False,acquire=False):
    manifest=SCORE36 if truth else IMAGES36
    plan=plan36();frozen_file(RESERVE36,plan)
    rows,jobs=paths36(plan,truth)
    if not acquire:return
    if not manifest.exists():
        public36.store_one=save_public36;public36.path10=place36
        count=public36.fetch10(jobs[0])
        with ThreadPoolExecutor(4)as pool:
            for j,q in enumerate(pool.map(public36.fetch10,jobs[1:])):
                count+=q
                if j%20==0:print('verified',count,'of',len(rows),flush=True)
        assert count==len(rows)
    hashes={r['name']:sha09(place36(r))for r in rows}
    if not truth:
        assert len(set(hashes.values()))==plan['exposures']
        for rec in rows:
            with Image.open(place36(rec),formats=['PNG'])as img:
                assert img.size==(768,576)and not img.info and not img.getexif()
    frozen_file(manifest,dict(selection=sha09(RESERVE36),answer=truth,hashes=hashes))
    print('complete',len(hashes),'files',len(plan['names']),'groups',flush=True)
if __name__=='__main__':
    try:collect36('score'in sys.argv,'get'in sys.argv)
    except (urllib.error.URLError,ConnectionError,TimeoutError)as e:
        print('public download failed',type(e).__name__,getattr(e,'code',None),type(getattr(e,'reason',None)).__name__,flush=True)
        sys.exit(2)
