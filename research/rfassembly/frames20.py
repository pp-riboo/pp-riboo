"""Deidentified inputs. Use public pre-existing exposure splits verbatim for the 31146 comparison."""
from turntable20 import *
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
CACHE20=S20/'gray'
def gray20(a,crop=False):
    assert a.ndim in [2,3]and min(a.shape[:2])>0
    if a.ndim==2:g=a
    else:g=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY)
    if crop:
        low=np.median(np.concatenate([g[0],g[-1],g[:,0],g[:,-1]]))
        hit=(np.abs(g.astype('f')-low)>12).astype('u1')
        y,x=np.nonzero(hit)
        if len(y)>=8:
            l=max(0,x.min()-1);r=min(g.shape[1],x.max()+2)
            t=max(0,y.min()-1);b=min(g.shape[0],y.max()+2)
            if min(r-l,b-t)>=4:g=g[t:b,l:r]
    border=np.median(np.concatenate([g[0],g[-1],g[:,0],g[:,-1]]))
    h,w=[max(1,int(round(v*158/max(g.shape))))for v in g.shape]
    fit=cv2.resize(g,(w,h),interpolation=cv2.INTER_AREA if max(g.shape)>158 else cv2.INTER_LINEAR)
    raw=np.full((192,192),int(border),'u1');y=(192-h)//2;x=(192-w)//2
    raw[y:y+h,x:x+w]=fit
    return raw
def from20(root,name):
    p=root/name
    assert re.fullmatch(r'[a-zA-Z0-9_./-]+',name)and p.resolve().is_relative_to(root.resolve())and not p.is_symlink()
    return p
def annotations20(split):
    q=shelf20()
    if split in ('train','dev','test'):
        if split=='test':assert FREEZE20.is_file()
        labels=read09(PHOTO20)
        rows=[('photo',a['part'],from20(BODY19,'real/'+a['id']+'.png'),a['pixel_sha256'])for a in labels if a['split']==split]
        assert len(rows)==len(q['split'][split])
    elif split in ('extra_dev','extra_test'):
        if split=='extra_test':assert FREEZE20.is_file()
        records=read09(OLD20)
        v=[records[j]for j in q['control'][split[6:]]]
        rows=[('extra',a['part_id'],from20(OLD20.parent,a['path']),a['sha256'])for a in v]
    elif split=='simulated':
        rows=[]
        for c in ('lego3d','hazelzet-full'):
            for a in read09(EXT20/(c+'.json')):
                rows.append((c,a['part'],from20(EXT20,a['file']),a['sha256']))
        assert len(rows)==len(set(r[3]for r in rows))==42000
        for k in roster20('base'):
            files=sorted((BODY19/'depth/cad'/k).glob('*.jpg'))
            assert len(files)==72
            rows.extend(('earlier',k,p,'')for p in files)
    else:raise ValueError('unknown split')
    return rows
def onegray20(row):
    domain,k,p,h=row
    if domain=='photo':
        with Image.open(p,formats=['PNG'])as img:
            assert not img.getexif() and img.mode=='RGB'
            assert h==hashlib.sha256(str(img.size).encode()+img.tobytes()).hexdigest()
            pixels=np.asarray(img)
        digest=sha09(p)
    else:
        digest=sha09(p)
        assert h==''or digest==h
        frame=cv2.imread(str(p),cv2.IMREAD_COLOR)
        assert frame is not None
        pixels=frame[:,:,::-1].copy()
    out=gray20(pixels,domain in ('lego3d','hazelzet-full'))
    return out,digest
def cachefile20(role):
    assert role in ('simulated','train','dev','extra_dev','test','extra_test','query')
    return CACHE20/(role+'.npy')
def base20(role):
    paths={'simulated':[EXT20/(f+'.json')for f in ['lego3d','hazelzet-full']],'query':[TURN20/'query.json']}
    return dict(protocol=sha09(SOURCES20),code=sha09(A/'frames20.py'),sources=[sha09(p)for p in paths.get(role,[])],role=role)
def cache20(role):
    cv2.setNumThreads(1)
    CACHE20.mkdir(exist_ok=True)
    p=cachefile20(role);stamp=p.with_suffix('.json')
    if stamp.is_file():return load20(role)
    assert not p.exists()
    assert (role in ('test','extra_test'))==FREEZE20.is_file()
    labels=[];domains=[];digests=[];t=time.perf_counter()
    if role=='query':
        n=len(roster20('train'))*NFIT20
        dest=np.lib.format.open_memmap(p,mode='w+',dtype='u1',shape=(n,192,192))
        for j,k in enumerate(keys20(role)):
            batch=getturn20(role,k)[0];dest[j*NFIT20:(j+1)*NFIT20]=batch
            domains+=['generated']*len(batch);labels+=[k]*len(batch)
            digests.append(checkturn20(role)[k])
    else:
        rows=annotations20(role);n=len(rows)
        dest=np.lib.format.open_memmap(p,mode='w+',dtype='u1',shape=(n,192,192))
        with ThreadPoolExecutor(6)as pool:
            for j in range(0,n,2048):
                for ix,(image,tag)in enumerate(pool.map(onegray20,rows[j:j+2048]),j):
                    dest[ix]=image
                    labels.append(rows[ix][1]);domains.append(rows[ix][0]);digests.append(tag)
                if j%8192==0:print('cached',role,min(n,j+2048),n,round(time.perf_counter()-t,1),flush=True)
    dest.flush()
    del dest
    assert len(labels)==len(domains)==n
    frozen_file(stamp,dict(config=base20(role),pixels=sha09(p),sources=hashlib.sha256(''.join(digests).encode()).hexdigest(),
        labels=labels,domains=domains))
    print(role,len(labels),Counter(domains),len(set(labels)),flush=True)
def load20(role):
    p=cachefile20(role)
    if role in ('test','extra_test'):assert FREEZE20.exists()
    z=read09(p.with_suffix('.json'))
    assert z['config']==base20(role)and z['pixels']==sha09(p)
    arr=np.load(p,mmap_mode='r',allow_pickle=False)
    assert arr.shape==(len(z['labels']),192,192)
    return arr,z['labels'],z['domains']
if __name__=='__main__':
    for k in sys.argv[1:]:cache20(k)
