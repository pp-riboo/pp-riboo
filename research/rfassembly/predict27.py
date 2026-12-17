"""Seal photo-only forecasts before reading any audit targets. Inputs are decoded RGB and a fixed CAD catalog."""
from camera27 import *
from fresh24 import OUT24,FRESH24
SENSOR27=S27/'settings.json'
FROZEN27=S27/'choice.json'
NAMES27=('v21','v25','frozen','joint')
KINDS27=('whole_previous','common','masked','blended','with_prior')
SCORING27=dict(primary='7 RGB views, both detection and ID from RGB, 286 external shapes, box IoU >=0.50 with one-to-one matching. Report out-of-catalog as a miss. Use only CAD value or match selected by v26 development, raw proposal crop. .35 fixed, also .45.',
    diagnostic='v21 5 tiles .35. Separate fixed diagnostics at .35 include 90% matte with predicted mask, equal-weight fusion, and 25% classifier prior (trained IDs only). Never give a detected mask a truth box.',
    sparse='At least 80 visible pixels and box sides >=6. Count definite outside-background boxes, not unmatched unannotated parts. Fully visible and hidden slots are distinct. Describe uncertainty by scene.',
    split='Development first. Select no model using fresh images. Capture forecasts on every held-out real frame before generating proxy instance labels. CAD uses the entire assembly design list as a second, distinct book-specific mode.',
    use='part suggestions only. No automatic approval. No adjustment of camera threshold from a test result.')
def setup27():
    q=read09(CHOSEN26)
    assert q['input_order_equal']and q['protocol']==sha09(RUN26)
    assert len(list26('common'))==286
    return dict(models={v:describe27(v)for v in NAMES27},chosen=q['best']if q['best']!='base'else'v25',
         code=codes24('camera27 predict27 advance26 metrics25 proposals21 scores26 match20'),
         prior=sha09(CHOSEN26),catalog=sha09(INDEX26),method=SCORING27,views=FRAMING27,
         source=sha09(INPUT24),received=sha09(FRESH24),cohorts=sha09(EXTRA25),approved=False)
def setup_load27():
    assert read09(SENSOR27)==setup27()
    return read09(SENSOR27)
@lru_cache(None)
def indices27(z):
    assert z in ('dev','audit')
    return [(n,k)for n,b in manifest24()['names'][z].items()for k in b]
def rgb27(z,ident):
    n,k=ident
    if z=='audit':
        p=OUT24/n/'image'/(k+'.png')
        assert sha09(p)==read09(FRESH24)['files'][p.relative_to(OUT24).as_posix()]
    else:
        assert z=='dev'
        p=MAP24/z/n/(k+'-rgb.png')
    raw=np.frombuffer(p.read_bytes(),'u1')
    a=cv2.imdecode(raw,cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    assert a.shape==(EDGE24*3//4,EDGE24,3)
    return a[:,:,::-1].copy()
def npsave27(path,table):
    assert path.resolve()==path and path.is_relative_to(S27)
    path.parent.mkdir(exist_ok=True,parents=True)
    if not path.exists():
        with path.open('xb')as f:np.savez_compressed(f,**table)
    with np.load(path,allow_pickle=False)as d:
        assert set(d)==set(table)
        for k in d.files:assert np.array_equal(d[k],table[k])and np.isfinite(d[k]).all()
    return sha09(path)
def regional27(w,h,gallery,keys,crops,step=680):
    codes=n_codes27(h)
    arr=defaultdict(list)
    for j in range(0,len(crops),step):
        for v in ('raw','mask'):
            feature=features27(w,h,crops[j:j+step],v)
            d=scores27(gallery,feature,keys,codes)
            for k,r in d.items():
                # Scale the similarity fields before combining retrieval and prior terms.
                arr[v+'_'+k].append((scales20(r)if k in ('value','raw')else r).numpy())
    return {k:np.concatenate(v)for k,v in arr.items()}
def segment27(net,images,modes):
    preds=[];tic=perf_counter()
    for j in range(0,len(images),2):
        group=images[j:j+2]
        preds.extend(detect27(net,group,modes))
        if j%100==0:print('RF masks',j+len(group),len(images),int(perf_counter()-tic),'s',flush=True)
    return preds
def pack27(preds,modes):
    # Keep the mask pixels (not the camera background) for later blind alignment diagnostics.
    crops=[];boxes=[];end=0;rows=[];pixel=[]
    for mode in modes:
        for p in preds:
            entry=p[mode]
            k=len(entry.boxes)
            crops.append(entry.crops);boxes.append(entry.boxes)
            pixel.extend(m.reshape(-1)for m in entry.masks)
            rows.append([end,end+k]);end+=k
    assert end>0
    lengths=np.int64([len(t)for t in pixel]);pos=np.r_[0,lengths.cumsum()]
    return np.concatenate(crops),dict(bounds=np.int32(rows),boxes=np.concatenate(boxes),mask_bounds=pos,masks=np.packbits(np.concatenate(pixel)))
def unmask27(table,j):
    lo,hi=table['mask_bounds'][j:j+2];b=table['boxes'][j]
    y,x=slices27(b)
    a=np.unpackbits(table['masks'][lo//8:(hi+7)//8])[lo%8:lo%8+(hi-lo)]
    return a.reshape(y.stop-y.start,x.stop-x.start).astype(bool)
def path27(z,v):
    assert z in ('dev','audit')and v in NAMES27
    return S27/z/v
def forecasts27(z,v,allow=True):
    root=path27(z,v)
    if z=='audit'and allow:assert read09(FROZEN27)['settings']==sha09(SENSOR27)
    rec=read09(root/'forecast.json')
    assert rec['settings']==sha09(SENSOR27)and rec['version']==v and rec['role']==z
    assert rec['inputs']==[list(x)for x in indices27(z)]
    assert rec['file']==sha09(root/'data.npz')
    with np.load(root/'data.npz',allow_pickle=False)as saved:
        data={k:saved[k]for k in saved.files}
    assert len(data['bounds'])==len(rec['inputs'])*len(rec['modes'])
    return NS(meta=rec,table=data)
def encode27(w,h,gallery,keys,images,modes):
    preds=segment27(w.net,images,modes)
    cr,tab=pack27(preds,modes)
    for t in range(0,len(tab['boxes']),47):
        m=unmask27(tab,t)
        f=int(np.searchsorted(tab['bounds'][:,1],t,side='right'))
        modeidx,frame=divmod(f,len(images))
        assert np.array_equal(m,preds[frame][modes[modeidx]].masks[t-tab['bounds'][f,0]])
    del preds
    print('scoring',len(cr),'detected regions',flush=True)
    scores=regional27(w,h,gallery,keys,cr)
    return dict(**tab,**scores)
@torch.inference_mode()
def predict27(z,v):
    if z=='audit':assert read09(FROZEN27)['settings']==sha09(SENSOR27)
    assert z in ('dev','audit')and v in NAMES27
    root=path27(z,v)
    if (root/'forecast.json').is_file():
        forecasts27(z,v)
        return
    ids=indices27(z)
    tic=perf_counter()
    train=setup_load27()
    seed25(SEED26)
    print('camera',z,v,len(ids),flush=True)
    w,h=model27(v)
    keys=list26('common')
    gallery=gallery27(w,h,keys)
    images=[rgb27(z,ident)for ident in ids]
    modes=['center','base']if v=='v21'else['center']
    data=encode27(w,h,gallery,keys,images,modes)
    ref=npsave27(root/'data.npz',data)
    rec=dict(settings=sha09(SENSOR27),version=v,role=z,inputs=[list(x)for x in ids],
          modes=modes,digests=[hashlib.sha256(x.tobytes()).hexdigest()for x in images],
          names=keys,file=ref,model=train['models'][v],cases=len(ids),proposals=len(data['boxes']))
    frozen_file(root/'forecast.json',rec)
    forecasts27(z,v)
    print('sealed',z,v,rec['cases'],rec['proposals'],int(perf_counter()-tic),'seconds',flush=True)
def table27(memo,mode='center',cut=.35):
    n=len(memo.meta['inputs']);i=memo.meta['modes'].index(mode)*n
    for a,b in memo.table['bounds'][i:i+n]:
        data=memo.table['boxes'][a:b]
        keep=int((data[:,4]>=cut).sum())
        assert np.all(np.diff(data[:,4])<=0)
        yield slice(a,a+keep)
def scoremix27(table,score,method='common'):
    assert method in KINDS27
    raw=table['raw_'+score]
    m=table['mask_'+score]
    if method in ('whole_previous','common'):return raw
    if method=='masked':return m
    if method=='blended':return (m+raw)*.5
    return (raw+m)*.375+(table['raw_training']+table['mask_training'])*.125
if __name__=='__main__':
    for x in sys.argv[1:]:
        if x=='setup':frozen_file(SENSOR27,setup27());print('locked',setup_load27()['chosen'],flush=True)
        else:
            z,v=x.split(':')
            predict27(z,v)
