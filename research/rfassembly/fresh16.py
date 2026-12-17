"""Anonymous byte-range retrieval for the fixed MobileBrick extension. Small stripped PNGs, no user data."""
import phone15 as phone
from phone15 import *
S16=P/'v16';DATA16=S16/'phone'
PLAN16=read09(A/'protocol16.json')
PICK16=S16/'source.json'
LOCK16=S16/'decision.json';PRED16=S16/'predictions.json'
def reserve16():
    previous=set(read09(IMG15/'images.json')['hashes'])
    for p in PAST15:previous.update(re.findall(r'test/[a-z_]+/image/[0-9]+[.]jpg',p.read_text(encoding='utf8')))
    source=verified15()
    selected={}
    used=set()
    for role in ('train','dev','test'):
        seqs=sorted(source['images'])if role=='test'else source['development'][role]
        selected[role]={}
        for name in seqs:
            root=('test/'if role=='test'else 'train/')+name
            earlier=previous if role=='test'else {root+'/image/'+k+'.jpg'for k in seq_stems(name)}
            remains=sorted({k for k in ROWS if k.startswith(root+'/image/')and k.endswith('.jpg')}-earlier)
            count=min(len(remains),PLAN16['phone_count'][role])
            assert count>0
            chosen=samples(remains,count)
            assert not any(s in used for s in chosen)
            if role=='test':
                assert all(not (SRC15/name/'image'/Path(k).name).exists() for k in chosen)
                assert count==7
            used.update(chosen)
            selected[role][name]=[Path(k).stem for k in chosen]
    return dict(items=selected,old=sha09(BOOK15),protocol=sha09(A/'protocol16.json'),code=sha09(A/'fresh16.py'),archive=sha09(IDX),
          fetch=sha09(A/'phone15.py'),home='https://code.active.vision/MobileBrick/',label_use='Train and dev masks only. Test masks and calibration unavailable to inference.')
@lru_cache(1)
def selection16():
    a=read09(PICK16)
    assert a==reserve16()
    return a['items']
def loc16(item):
    source,name,field,s=item['name'].split('/')
    assert source in ('test','train')and re.fullmatch('[a-z0-9_]+',name)
    assert field in ('pose','intrinsic','image','mask')and re.fullmatch('[0-9]+[.](jpg|png|txt)',s)
    if field=='image':s=s[:-3]+'png'
    f=DATA16/source/name/field/s
    if f.is_symlink()or not f.resolve().is_relative_to(DATA16.resolve()):raise ValueError('unsafe output')
    return f
def group16(role):
    return {'learn':['train','dev'],'test':['test'],'truth':['test']}[role]
def lookup16(part,name,key,field):
    stem=('test/'if part=='test'else 'train/')+name+'/'+field+'/'+key
    ext={'image':'jpg','mask':'png','pose':'txt','intrinsic':'txt'}
    return ROWS[stem+'.'+ext[field]]
def download16(mode):
    cols={'learn':['image','mask','pose','intrinsic'],'test':['image'],'truth':['mask','pose','intrinsic']}[mode]
    if mode=='truth':assert PRED16.is_file()
    if mode=='test':assert LOCK16.is_file()
    items=[]
    for role in group16(mode):
        for name,seq in selection16()[role].items():
            for k in seq:
                for field in cols:items.append(lookup16(role,name,k,field))
    assert all(z['size']<5000000 for z in items)
    jobs=ranges10(items)
    print(mode,len(items),'requests',len(jobs),sum(b-a+1 for a,b,_ in jobs),'bytes',flush=True)
    if '--plan'in sys.argv:return
    cv2.setNumThreads(1)
    saved=phone.dest15
    try:
        phone.dest15=loc16
        with ThreadPoolExecutor(4)as pool:
            for j,k in enumerate(pool.map(phone.get15,jobs)):
                if j%80==79:print('completed ranges',j+1,'of',len(jobs),flush=True)
    finally:phone.dest15=saved
    from PIL import Image
    hashes={}
    for item in items:
        f=loc16(item)
        hashes[item['name']]=sha09(f)
        if '/image/'in item['name']:
            with Image.open(f,formats=['PNG'])as z:
                assert not z.info and not z.getexif()and z.size==(384,384)
    assert len(hashes)==len(items)
    frozen_file(DATA16/(mode+'.json'),dict(plan=sha09(PICK16),hashes=hashes))
    print('verified',len(hashes),mode,flush=True)
@lru_cache(3)
def receipt16(mode):
    q=read09(DATA16/(mode+'.json'));assert q['plan']==sha09(PICK16)
    return q['hashes']
def field16(role,n,stem,field):
    if role=='test':
        if field!='image':assert PRED16.is_file()
        assert LOCK16.is_file()
    mode='learn' if role!='test'else 'test'if field=='image'else 'truth'
    item=lookup16(role,n,stem,field);path=loc16(item)
    assert receipt16(mode)[item['name']]==sha09(path)
    if field=='image':return cv2.imread(str(path),1)[:,:,::-1].copy()
    if field=='mask':return cv2.imread(str(path),0)>0
    return np.loadtxt(path)
def calibration16(role,n,stem):
    e=field16(role,n,stem,'pose');k=field16(role,n,stem,'intrinsic')
    e[:3,3]*=1000;k[0,2]-=240;k[:2]*=384/1440
    return e,k
if __name__=='__main__':
    frozen_file(PICK16,reserve16())
    download16(sys.argv[1])
