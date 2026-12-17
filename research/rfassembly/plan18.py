"""Physical training split, distinct evaluation images and reproducible generation."""
from fresh16 import *
S18=P/'v18'
GUIDE18=read09(A/'protocol18.json')
CHOICE18=S18/'sources.json'
IM18=S18/'mobile'
LOCK18=S18/'decision.json'
INFER18=S18/'estimates.json'
SEED18=GUIDE18['seed']
def plan18():
    prior=set(read09(IMG15/'images.json')['hashes'])|set(read09(DATA16/'test.json')['hashes'])
    for p in PAST15:prior.update(re.findall(r'test/[a-z_]+/image/[0-9]+[.]jpg',p.read_text(encoding='utf8')))
    chosen={};info={};ignored=[]
    for name in selection16()['test']:
        avail=sorted(k for k in ROWS if k.startswith(f'test/{name}/image/')and k.endswith('.jpg')and k not in prior)
        assert all(not (SRC15/name/'image'/Path(k).name).exists()for k in avail)
        if len(avail)<5:ignored.append(name);continue
        selected=samples(avail,5)
        assert len(set(selected))==5
        chosen[name]=[Path(k).stem for k in selected]
        info[name]=len(avail)
    assert len(chosen)==16
    return dict(protocol=sha09(A/'protocol18.json'),code=sha09(A/'plan18.py'),frames=chosen,available=info,skipped=ignored,
         archive=sha09(IDX),prior=[sha09(a)for a in [*PAST15,IMG15/'images.json',DATA16/'test.json']],
         note='No validation or test use in training. Same 16 models, new photographs. Camera/region data withheld until after a complete prediction record.')
@lru_cache(1)
def subset18():
    a=read09(CHOICE18)
    assert a==plan18()
    return a['frames']
def path18(row):
    p=loc16(row);key=p.relative_to(DATA16)
    assert key.parts[0]=='test'and key.parts[1]in subset18()
    q=IM18/key
    assert q.resolve().is_relative_to(IM18.resolve())and not q.is_symlink()
    return q
def fetch18(mode):
    assert LOCK18.is_file()and mode in ('test','truth')
    if mode=='truth':assert INFER18.is_file()
    else:assert not INFER18.exists()
    fields=['image'] if mode=='test'else ['mask','pose','intrinsic']
    items=[lookup16('test',n,t,f)for n,s in subset18().items()for t in s for f in fields]
    assert len(items)==80*len(fields)and max(k['size']for k in items)<5000000
    tasks=ranges10(items)
    cv2.setNumThreads(1)
    saved=phone.dest15
    try:
        phone.dest15=path18
        with ThreadPoolExecutor(4)as pool:
            for j,k in enumerate(pool.map(phone.get15,tasks)):
                if j%20==19:print('receipts',j+1,'of',len(tasks),flush=True)
    finally:phone.dest15=saved
    from PIL import Image
    hashes={}
    for z in items:
        p=path18(z)
        if mode=='test':
            with Image.open(p,formats=['PNG'])as f:
                assert f.size==(384,384)and not f.info and not f.getexif()
        hashes[z['name']]=sha09(p)
    frozen_file(IM18/(mode+'.json'),dict(choice=sha09(LOCK18),hashes=hashes))
    print('verified',len(hashes),mode,flush=True)
def field18(name,t,f):
    assert LOCK18.is_file()
    if f!='image':assert INFER18.is_file()
    mode='test'if f=='image'else'truth'
    z=lookup16('test',name,t,f)
    path=path18(z);rec=read09(IM18/(mode+'.json'))
    assert rec['choice']==sha09(LOCK18) and rec['hashes'][z['name']]==sha09(path)
    if f=='image':return cv2.imread(str(path),1)[:,:,::-1].copy()
    if f=='mask':return cv2.imread(str(path),0)>0
    return np.loadtxt(path)
if __name__=='__main__':
    frozen_file(CHOICE18,plan18());print('registered',len(subset18()),flush=True)
    if len(sys.argv)>1:fetch18(sys.argv[1])
