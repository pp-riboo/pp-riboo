"""Replay v11 development RGB, generate new training RGB, and hold all future test camera seeds until the model is frozen."""
from bank12 import *
from correspond12 import *
from scopelock11 import verify_scope11
INPUT12=HOME12/'observations'
SEAL12=HOME12/'decision.json'
PRED12=HOME12/'predicted.json'
PAIR12=PLAN12['neutral_pairs']
def dependency12():
    return dict(sources={k:sha09(A/k)for k in ['protocol12.json','bank12.py','capture12.py','correspond12.py','finepose12.py','scopecam11.py']},
        products=sha09(BK12),dev=sha09(ALIGN12/'dev.json'),v11=sha09(FULL/'lock.json'),choice=verify_scope11()['selected'])
def raw12(which,i,record):
    assert which in ('dev','train','test')
    if which=='test':assert SEAL12.is_file()
    geo=handed11(mesh_of(record['part'],record['geometry']))
    # 215 unique seed increments per item. Disjoint offsets for the three image pools and all prior work.
    offset={'train':29000,'dev':0,'test':59000}[which]
    studio=unit_mesh(geo)
    images,labs,areas=frames11(record,which,i+offset,geo)
    masks=list(areas)
    if which=='train':
        for j,kind in enumerate(PLAN12['extra_pairs']):
            # On TRAIN only, sample a small visible footprint more frequently.
            take=1 if j<8 else 5
            options=[]
            for t in range(take):
                seed=76000+i*100+j*6+t
                pair,meta,mask=camera_pair(record['part'],record['add'],studio,which,seed,kind)
                pixels=meta['visible'][0]
                cost=abs(np.log((1.+pixels)/150.))+6.*(meta['equal']or meta['changed_pixels'][0]<12)
                options.append((cost,pair,meta,mask))
                if take>1 and not meta['equal']and 75<=pixels<256 and meta['changed_pixels'][0]>8:break
            _,pair,meta,mask=min(options,key=lambda x:x[0])
            images.extend(pair);labs.append(meta);masks.append(mask)
    assert len(labs)*2==len(images)
    h=hashlib.sha256(b''.join(p.tobytes()for p in images)).hexdigest()
    if which=='dev':assert read09(FULLD/'dev'/f'{i:03}.json')['rgb']==h
    return geo,images,labs,np.stack(masks),h
def aliases12():
    return np.int32([j*2+k for j in PAIR12 for k in [0,1]])
def select_keys12(d,keys):
    return {k:d[k]for k in keys}
def fields12(net,head,oc,split,i,record,geo,images):
    # Images and the unmodified geometry only. No edited-site, mask or pair information.
    kw=(geo,record['part'],record['add'])
    key='v12-'+record['id']
    reference=None
    if split=='dev':
        out=oldcase12(i)
        baseline=site_fields11('dev',i)
        assert len(out['im'])==len(images)
    elif split=='test':
        out,baseline=observe12(net,head,oc,key,*kw,images,baseline=True)
        baseline=select_keys12(baseline,BASEFIELDS12)
    else:out=observe12(net,head,oc,key,*kw,images)
    main=select_keys12(out,TRAINFIELDS12)
    subset=aliases12()
    z=observe12(net,head,oc,key+'-neutral',*kw,[images[j]for j in subset],False,split!='train')
    if split!='train':
        neutral,base=z
        reference=concat11([select_keys12(baseline,BASEFIELDS12),select_keys12(base,BASEFIELDS12)])
    else:neutral=z
    assert np.array_equal(neutral['im'],main['im'][subset])
    d=concat11([main,select_keys12(neutral,TRAINFIELDS12)])
    if reference is not None:assert np.array_equal(reference['im'],d['im'])
    return d,reference
BASEFIELDS12='im surface field site obs valid old ids usable flag new'.split()
TRAINFIELDS12=BASEFIELDS12+' hi ref cam quality fg rgb_known edge_summary'.split()
def output12(split,i):
    folder=INPUT12/split
    return [folder/f'{i:03}{name}'for name in ['.json','.npz','-targets.npz','-base.npz']]
def render12(net,head,oc,split,i,record,src):
    mark,fp,answers,before=output12(split,i)
    if mark.is_file():
        meta=read09(mark)
        assert meta['source']==src and meta['id']==record['id']
        for prop,path in [('data',fp),('labels',answers),('old',before)]:
            if prop in meta:assert sha09(path)==meta[prop]
        return sha09(mark)
    geo,photos,labs,masks,digest=raw12(split,i,record)
    core,ref=fields12(net,head,oc,split,i,record,geo,photos)
    assert all(np.isfinite(x).all()for x in core.values())
    keys=[*range(len(labs)),*PAIR12]
    if not answers.exists():
        with answers.open('xb')as f:np.savez_compressed(f,scenes=json.dumps([labs[x]for x in keys]),regions=masks[keys],digest=digest)
    else:
        with np.load(answers,allow_pickle=False)as a:
            assert str(a['digest'])==digest and np.array_equal(a['regions'],masks[keys])
    def write(path,arrays):
        if not path.exists():
            with path.open('xb')as f:np.savez(f,**arrays)
        else:
            with np.load(path,allow_pickle=False)as a:
                for k,v in arrays.items():np.testing.assert_allclose(a[k],v,rtol=.001,atol=.002)
    write(fp,core)
    detail=dict(source=src,id=record['id'],count=len(photos),rgb=digest,neutral=len(PAIR12)*2,data=sha09(fp),labels=sha09(answers))
    if ref is not None:
        write(before,ref);detail['old']=sha09(before)
    frozen_file(mark,detail)
    return sha09(mark)
def prepare12(splits):
    cv2.setNumThreads(1);torch.set_num_threads(2)
    config=dependency12()
    frozen_file(INPUT12/'basis.json',config)
    src=sha09(INPUT12/'basis.json');net,head=load9();oc=load_oc()
    for split in splits:
        if split=='test':assert SEAL12.is_file()
        assert split in ('dev','train','test')
        rows=groups12()[split]
        (INPUT12/split).mkdir(parents=True,exist_ok=True)
        start=perf_counter();keys=[]
        for j,row in enumerate(rows):
            keys.append(render12(net,head,oc,split,j,row,src))
            if j==0 or (j+1)%20==0:
                print('poses',split,j+1,len(rows),'s',round(perf_counter()-start,1),flush=True)
        frozen_file(INPUT12/(split+'.json'),dict(items=keys,source=src))
        print('ready',split,len(keys),'s',round(perf_counter()-start,1),flush=True)
@lru_cache(3)
def listing12(split):
    manifest=read09(INPUT12/(split+'.json'))
    assert manifest['source']==sha09(INPUT12/'basis.json')and len(manifest['items'])==len(groups12()[split])
    return manifest['items']
def item12(split,i,truth=False,prior=False):
    mark,photo,gt,base=output12(split,i)
    assert sha09(mark)==listing12(split)[i]
    record=read09(mark)
    assert record['id']==groups12()[split][i]['id']and record['source']==sha09(INPUT12/'basis.json')
    key,path=('old',base)if prior else ('data',photo)
    assert sha09(path)==record[key]
    with np.load(path,allow_pickle=False)as a:out=dict(a)
    if not truth:return out
    if split=='test':assert PRED12.is_file()
    assert sha09(gt)==record['labels']
    with np.load(gt,allow_pickle=False)as a:
        assert str(a['digest'])==record['rgb']
        return out,json.loads(str(a['scenes'])),a['regions']
if __name__=='__main__':prepare12(sys.argv[1:])
