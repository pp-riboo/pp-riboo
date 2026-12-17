"""Design comparison gallery. Frozen, broad catalog independent of mobile evaluation annotations."""
from render25 import *
from turntable20 import getturn20,roster20,keys20,NREF20,NFIT20,show20,prep20,TURN20
S26=P/'v26'
SEED26=82653
INDEX26=S26/'classes.json'
BINS26=S26/'gallery'
SIGN26=BINS26/'ready.json'
# Move redirects on LDraw. Keep printed variants and actual mold variations separate.
REDIRECT26={'3023b':'3023','3665a':'3665','3660a':'3660','60481a':'60481','3040':'3040b','3062':'3062b','4073':'6141'}
def norm26(stem):
    k=stem.removesuffix('.dat')
    return REDIRECT26.get(k,k)
def register26():
    legacy=roster20('train')
    assert len(legacy)==256 and all(norm26(k)==k for k in legacy)
    classes=set(legacy)
    classes.update(norm26(q)for q in read09(CAD25/'train.json')['labels'])
    classes.update(norm26(q)for q in read09(MAP24/'train.json')['observed_shapes'])
    group=legacy+sorted(classes-set(legacy))
    assert len(group)==len(set(group))
    display=set(legacy)
    display.update(str(q)for d in CATALOG24.values()for q in d.values())
    display.update('14716 22886 2453 2454 2877 3460 3033 3036 3037 3038 3039 3040b 3043 3062b 3297 3298 3660 3665 3684 3685 3747b 3941 3942c 4150 4162 4286 4460b 4477 60477 60479 60481 6636 85984 87580 92438 92946 98138 11477 3245c 3068b 3069b 3070b 87079 87087 2431 2420 2357 4490 30357 4070 30145 30237 30374 60470b'.split())
    # The general candidate list includes the old open-lookup base and classic brick, plate, slope and tile families.
    global_index=legacy+sorted(display-set(legacy))
    dev=set(group)|set(global_index)
    dev.update(norm26(p['design'])for q in reserve25()['dev']for p in q['part'])
    validation=group+sorted(dev-set(group))
    assert all(re.fullmatch('[0-9a-z]+',k)for k in dev)
    for k in sorted(dev):local(k+'.dat')
    return dict(train=group,common=global_index,development=validation,original=legacy,
       sources=dict(context=sha09(CAD25/'train.json'),surfaces=sha09(MAP24/'train.json'),products=sha09(EXTRA25)),
       program=codes24('catalog26 turntable20 omrshape10'),redirect=REDIRECT26,
       policy='The common vocabulary is a fixed design library. It never shrinks to the correct shapes of a test photo. Report out-of-library as a miss. CAD manual studies report separate book-constrained results. Training positives include only training roles. No approval.')
@lru_cache(1)
def books26():
    data=read09(INDEX26);assert data['program']==codes24('catalog26 turntable20 omrshape10')
    return data
def list26(name):return books26()[name]
def fname26(k):
    assert re.fullmatch(r'[0-9a-z]+',k)
    return BINS26/('part-'+k+'.npy')
def render_bank26(k):
    if k in keys20('gallery'):return getturn20('gallery',k)[0]
    if k in keys20('extension'):return getturn20('extension',k)[0]
    src=prep20(k)
    seed=int(hashlib.sha256(f'catalog26 {SEED26} {k}'.encode()).hexdigest()[:12],16)
    rng=np.random.default_rng(seed)
    return np.stack([show20(src,rng,j,False)[0]for j in range(NREF20)])
def single26(k):
    p=fname26(k);m=p.with_suffix('.json')
    assert p.parent.resolve()==BINS26 and not p.is_symlink()
    if not p.is_file():
        a=render_bank26(k)
        assert a.shape==(NREF20,192,192)and a.dtype==np.uint8
        with p.open('xb')as f:np.save(f,a,allow_pickle=False)
    h=sha09(p)
    frozen_file(m,dict(book=sha09(INDEX26),shape=k,hash=h))
    return h
def create26():
    if not INDEX26.exists():frozen_file(INDEX26,register26())
    d=books26();BINS26.mkdir(exist_ok=True)
    print('retrieval shape counts',[(u,len(d[u]))for u in ('original','train','common','development')],flush=True)
    t=perf_counter();bank={}
    for k in d['common']+d['development']:
        if k in bank:continue
        bank[k]=single26(k)
        if len(bank)%64==0:print('generated gallery',len(bank),'seconds',round(perf_counter()-t,1),flush=True)
    frozen_file(SIGN26,dict(book=sha09(INDEX26),references=NREF20,files=bank))
    print('checked',len(bank),'designs',len(bank)*NREF20,'reference poses',flush=True)
def lookup26(k):
    p=fname26(k)
    assert read09(p.with_suffix('.json'))['hash']==sha09(p)
    a=np.load(p,mmap_mode='r',allow_pickle=False)
    assert a.shape==(NREF20,192,192)
    return a
if __name__=='__main__':
    cv2.setNumThreads(1);create26()
