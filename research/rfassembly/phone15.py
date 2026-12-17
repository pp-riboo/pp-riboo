"""Inventory, anonymous MobileBrick download and mechanical fold controls. No private or camera inputs to inference."""
from source10 import *
from extraphotos10 import CHAINS
from acquire10 import ranges10,ThreadPoolExecutor,URL,fmt10,sys,struct,urllib,NoRedirect,time
S15=P/'v15';IMG15=S15/'captures';SRC15=R/'alignment_v19/public/mobilebrick/test'
PLAN15=read09(A/'protocol15.json')
BOOK15=S15/'phones.json'
LOCK15=S15/'decision.json';PRED15=S15/'blinded.json'
PAST15=[R/'alignment_v19/source/acquisition.json',R/'multiview_v29/source/acquisition.json',R/'category_v55_scenecheck/selection.json',R/'category_v55_scenecheck/staging/geometry.json',T/'omrbank/audi/photos.json']
def train_family15():
    legacy=read09(R/'target_v50/scenes.json')
    roles={a['source_sequence'][6:]:a['role']for a in legacy if a['kind']in ('real','background')and a['source_sequence'].startswith('train/')}
    ban={k for chain in CHAINS for k in chain}
    tr=[k for k in groups('train')if roles.get(k,'train')=='train'and k not in ban]
    de=groups('dev')
    assert len(tr)==33 and len(de)==10
    atoms=lambda g:{part for x in g for part in x.split('_')}
    assert not atoms(tr)&atoms(de)
    assert not (atoms(tr)|atoms(de))&set(PLAN['audit_ids'])
    return dict(train=tr,dev=de)
def fresh15():
    prior=set()
    for p in PAST15:prior.update(re.findall(r'test/[a-z_]+/image/[0-9]+[.]jpg',p.read_text(encoding='utf8')))
    slots={}
    for name in sorted({k.split('/')[1]for k in ROWS if re.fullmatch(r'test/[a-z_]+/image/[0-9]+[.]jpg',k)}):
        all_keys=sorted(k for k in ROWS if k.startswith('test/'+name+'/image/')and k.endswith('.jpg'))
        unknown=sorted(set(all_keys)-prior)
        if not unknown:
            assert name=='audi'
            continue
        chosen=samples(unknown,PLAN15['phone_frames'])
        assert all(not (SRC15/name/'image'/Path(k).name).exists()for k in chosen)
        assert all(re.fullmatch('test/[a-z_]+/image/[0-9]+[.]jpg',k)for k in chosen)
        slots[name]=[Path(k).stem for k in chosen]
    # 32 frames from the v29 acquisition were already present in the v19 manifest.
    assert len(slots)==17 and len(prior)==465
    return slots
def inventory15():
    return dict(source=sha09(IDX),assembly=sha09(A/'protocol15.json'),code=sha09(A/'phone15.py'),
           manifests=[sha09(k)for k in PAST15]+[sha09(R/'target_v50/scenes.json')],
           issuer='https://code.active.vision/MobileBrick/',images=fresh15(),
           development=train_family15(),role='Official evaluation RGB in a custom pose benchmark. No evaluation record is a training example.')
@lru_cache(1)
def verified15():
    q=read09(BOOK15);assert q==inventory15()
    return q
def querylist15(keys):
    if 'image'not in keys:assert PRED15.is_file()
    rows=[]
    for group,names in verified15()['images'].items():
        for stem in names:
            for part,suffix in [('image','jpg'),('mask','png'),('pose','txt'),('intrinsic','txt')]:
                if part not in keys:continue
                k='test/'+group+'/'+part+'/'+stem+'.'+suffix
                assert k in ROWS and ROWS[k]['size']<6500000
                rows.append(ROWS[k])
    return rows
def dest15(item):
    _,name,part,key=item['name'].split('/')
    assert re.fullmatch('[a-z_]+',name)and re.fullmatch('[0-9]+[.](jpg|txt|png)',key)
    assert part in ('image','mask','pose','intrinsic')
    if part=='image':key=key[:-3]+'png'
    f=IMG15/name/part/key
    if f.is_symlink()or not f.resolve().is_relative_to(IMG15.resolve()):raise ValueError('unsafe cache')
    return f
def get15(task):
    start,end,rows=task
    if all(dest15(q).exists()for q in rows):return
    op=urllib.request.build_opener(NoRedirect)
    for j in range(4):
        try:
            with op.open(urllib.request.Request(URL,headers={'Range':f'bytes={start}-{end}'}),timeout=60)as resp:
                assert resp.status==206 and resp.headers.get('Content-Range')==f'bytes {start}-{end}/'+str(INDEX['zip_bytes'])
                buf=resp.read(end-start+2)
            assert len(buf)==end-start+1
            for q in rows:
                ix=q['offset']-start
                assert buf[ix:ix+4]==b'PK\x03\x04'
                z,extra=struct.unpack_from('<HH',buf,ix+26)
                assert buf[ix+30:ix+30+z].decode()==q['name']
                k=ix+30+z+extra
                fragment=buf[k:k+q['compressed']]
                assert q['compression']in(0,8)and len(fragment)==q['compressed']
                raw=fragment if q['compression']==0 else zlib.decompressobj(-15).decompress(fragment,q['size']+1)
                assert valid(raw,q)
                cooked=fmt10(raw,q['name'].split('/')[2])
                path=dest15(q);path.parent.mkdir(exist_ok=True,parents=True)
                if path.exists():assert path.read_bytes()==cooked
                else:
                    with path.open('xb')as out:out.write(cooked)
            return
        except (urllib.error.URLError,OSError,TimeoutError)as e:
            if j==3 or getattr(e,'code',None)in (401,403,404):raise RuntimeError('anonymous source unavailable')from None
            time.sleep(j+1)
def pull15(mode):
    keys=['image']if mode=='images'else ['mask','pose','intrinsic']
    inputs=querylist15(keys)
    agenda=ranges10(inputs)
    n=sum(b-a+1 for a,b,items in agenda)
    print('public records',mode,len(inputs),'requests',len(agenda),'bytes',n,flush=True)
    if '--plan'in sys.argv:return
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(4)as pool:
        for i,_ in enumerate(pool.map(get15,agenda),1):
            if i%35==0:print('read-only',i,'of',len(agenda),flush=True)
    values={q['name']:sha09(dest15(q))for q in inputs}
    assert len(values)==len(inputs)
    if mode=='images':
        assert len(set(values.values()))==len(inputs)
        from PIL import Image
        for r in inputs:
            with Image.open(dest15(r),formats=['PNG'])as p:assert p.size==(384,384)and not p.getexif()and not p.info
    frozen_file(IMG15/(mode+'.json'),dict(plan=sha09(BOOK15),hashes=values))
    print('verified',len(values),mode,flush=True)
if __name__=='__main__':
    frozen_file(BOOK15,inventory15())
    pull15('truth'if '--truth'in sys.argv else 'images')
