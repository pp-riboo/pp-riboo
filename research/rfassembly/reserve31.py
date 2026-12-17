"""Independent camera views of larger real LEGO sets. New photographs of known subjects, not another training pass."""
from plan18 import *
import acquire10 as public31
import urllib.error,io
S31=P/'v31'
FOLD31=S31/'reserve.json'
PHONE31=S31/'public'
RGB31=PHONE31/'rgb.json'
TARGET31=PHONE31/'truth.json'
SEAL31=S31/'saved-poses.json'
def reserve31():
    q=read09(CHOICE18)
    assert q==plan18()
    known=set(read09(IMG15/'images.json')['hashes'])|set(read09(DATA16/'test.json')['hashes'])|set(read09(IM18/'test.json')['hashes'])
    for p in PAST15:known.update(re.findall(r'test/[a-z_]+/image/[0-9]+[.]jpg',p.read_text(encoding='utf8')))
    names={};excluded=[];available={}
    for n in sorted(q['frames']):
        files=sorted(a for a in ROWS if a.startswith('test/'+n+'/image/')and a.endswith('.jpg')and a not in known)
        assert not any((SRC15/n/'image'/Path(f).name).exists()for f in files)
        assert len(files)==q['available'][n]-len(q['frames'][n])
        if len(files)<3:
            excluded.append(n);continue
        selected=samples(files,min(8,len(files)))
        assert len(selected)==len(set(selected))
        available[n]=len(files)
        names[n]=[Path(k).stem for k in selected]
    return dict(history=sha09(CHOICE18),script=sha09(A/'reserve31.py'),dataset=sha09(IDX),shots=names,available=available,excluded=excluded,
        unique=sum(len(z)for z in names.values()),model='Only the uncolored object surface as the target. Ordinary RGB frames independent of previous stored exposures. Known test object identities with newly sampled angles. Do not use any images or answers for training. Compare like for like with historic 80 frames separately.',
        terms='Only public Oxford ZIP data. Keep downsampled RGB without EXIF, no user photos, no identifiers. Internal and external camera files are numeric scoring data only. Do not redistribute.')
def storage31(r):
    a,n,field,filename=r['name'].split('/')
    assert a=='test'and re.fullmatch('[a-z_]+',n)and field in ('image','mask','pose','intrinsic')
    k=Path(filename).stem
    assert k.isnumeric()
    p=PHONE31/n/field/(k+('.png'if field in ('image','mask')else'.txt'))
    assert p.is_relative_to(PHONE31)and p.resolve()==p
    return p
def convert31(raw,r):
    assert valid(raw,r)
    p=storage31(r);p.parent.mkdir(parents=True,exist_ok=True)
    which=p.parent.name
    if which in ('intrinsic','pose'):
        # Serialize only a numeric matrix of a fixed size.
        matrix=np.loadtxt(io.BytesIO(raw))
        assert matrix.shape==((3,3)if which=='intrinsic'else(4,4))and np.isfinite(matrix).all()
        buf=io.BytesIO()
        np.savetxt(buf,matrix,fmt='%.17g')
        data=buf.getvalue()
    else:
        im=cv2.imdecode(np.frombuffer(raw,'u1'),(cv2.IMREAD_COLOR if which=='image'else cv2.IMREAD_GRAYSCALE)|cv2.IMREAD_IGNORE_ORIENTATION)
        assert im.shape[:2]==(1440,1920)
        result=cv2.resize(im,(768,576),interpolation=cv2.INTER_AREA if which=='image'else cv2.INTER_NEAREST_EXACT)
        ok,buf=cv2.imencode('.png',result,[cv2.IMWRITE_PNG_COMPRESSION,1])
        assert ok
        data=buf.tobytes()
    if not p.exists():
        with p.open('xb')as f:f.write(data)
    assert sha09(p)==hashlib.sha256(data).hexdigest()
def request31(group):
    assert group in ('images','truth')
    if group=='truth':assert SEAL31.is_file()
    op=['image']if group=='images'else['mask','intrinsic','pose']
    items=[lookup16('test',n,t,f)for n,values in read09(FOLD31)['shots'].items()for t in values for f in op]
    assert all(r['size']<6500000 and r['compressed']<6500000 and r['name'].startswith('test/')for r in items)
    assert public31.URL=='https://www.robots.ox.ac.uk/~victor/data/MobileBrick/MobileBrick_Mar23.zip'
    jobs=public31.ranges10(items)
    raw=sum(b-a+1 for a,b,v in jobs)
    assert 0<raw<330000000
    print('public request',group,len(items),'files',len(jobs),'ranges',raw,'bytes',flush=True)
    return items,jobs
def acquire31(group,commit):
    plan=reserve31()
    frozen_file(FOLD31,plan)
    items,jobs=request31(group)
    if not commit:return
    manifest=RGB31 if group=='images'else TARGET31
    if not manifest.exists():
        public31.path10=storage31;public31.store_one=convert31
        n=public31.fetch10(jobs[0])
        with ThreadPoolExecutor(4)as pool:
            for j,processed in enumerate(pool.map(public31.fetch10,jobs[1:])):
                n+=processed
                if j%30==0:print('verified files',n,flush=True)
        assert n==len(items)
    hashes={r['name']:sha09(storage31(r))for r in items}
    assert len(hashes)==len(items)
    if group=='images':
        from PIL import Image
        assert len(set(hashes.values()))==len(items)
        for r in items:
            with Image.open(storage31(r),formats=['PNG'])as f:assert f.size==(768,576)and not f.info and not f.getexif()
    frozen_file(manifest,dict(input=sha09(FOLD31),bytes='named public ranges only',group=group,hashes=hashes))
    print('complete',plan['unique'],'frames of',len(plan['shots']),'models',flush=True)
if __name__=='__main__':
    try:acquire31('truth'if 'truth'in sys.argv else'images','get'in sys.argv)
    except (urllib.error.URLError,ConnectionError,TimeoutError)as error:
        print('public data host unavailable',type(error).__name__,getattr(error,'code',None),type(getattr(error,'reason',None)).__name__)
        sys.exit(2)
