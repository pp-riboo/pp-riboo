"""Fixed parent observations for all slots, with supervisor-only labels in independent archives."""
from omrscore10 import *
from scopecam11 import *
from time import perf_counter
FULLD=FULL/'observations'
CHUNK11=24
def seal_sources11():
    sealed_omr()
    p=FULL/'source.json'
    files=['scopeplan11.json','scopebank11.py','scopecam11.py','scopeprep11.py']
    frozen_file(p,dict(parent=sha09(SCORE/'locked.json'),code={k:sha09(A/k)for k in files},
        bank=sha09(FULL/'test-codes.json'),train=sha09(BANK),original=lock_small(),rgb_count=len(SCENARIOS)*2))
    return sha09(p)
def concat11(parts):
    return {k:np.concatenate([v[k]for v in parts])for k in parts[0]}
@torch.no_grad()
def all_sites11(a,images,rows,added):
    # All physical part slots, under a single estimated registration. The step is a separate flag derived from CAD only.
    measurements,old=observe_panel(a,images,rows,list(range(1,len(rows)+1)),width=MAXS)
    measurements['new']=np.isin(measurements['ids'],added)
    assert np.all(measurements['new'].sum(1)==len(added))
    return measurements
def full_inputs11(net,head,oc,name,geometry,rows,added,images):
    assert len(rows)<=MAXS
    out=[]
    with adapted(name,geometry):
        for i in range(0,len(images),CHUNK11):
            chunk=images[i:i+CHUNK11]
            obs=capture10(net,head,oc,name,chunk)
            out.append(all_sites11(obs,chunk,rows,added))
    return concat11(out)
def one_piece11(net,head,oc,split,i,row,src):
    prefix=FULLD/split
    marker=prefix/f'{i:03}.json'
    path=prefix/f'{i:03}.npz';target=prefix/f'{i:03}-targets.npz'
    if marker.exists():
        r=read09(marker)
        assert r['source']==src and r['id']==row['id']
        assert r['data']==sha09(path) and r['answers']==sha09(target)
        return sha09(marker)
    geo=handed11(mesh_of(row['part'],row['geometry']))
    rgb,labels,masks=frames11(row,split,i,geo)
    h=hashlib.sha256(b''.join(p.tobytes()for p in rgb)).hexdigest()
    if not target.is_file():
        with target.open('xb')as f:np.savez_compressed(f,scenes=json.dumps(labels),regions=masks,digest=h)
    else:
        with np.load(target,allow_pickle=False)as f:assert str(f['digest'])==h
    data=full_inputs11(net,head,oc,'full11-'+row['id'],geo,row['part'],row['add'],rgb)
    assert data['obs'].shape==(len(rgb),MAXS,279)
    if not path.is_file():
        with path.open('xb')as f:np.savez(f,**data)
    else:
        with np.load(path,allow_pickle=False)as f:
            for k,x in data.items():np.testing.assert_allclose(x,f[k],rtol=.001,atol=.002)
    frozen_file(marker,dict(source=src,id=row['id'],rgb=h,data=sha09(path),answers=sha09(target),n=len(rgb)))
    return sha09(marker)
def prepare_data11(splits):
    torch.set_num_threads(2);cv2.setNumThreads(1)
    net,head=load9();oc=load_oc()
    src=seal_sources11()
    for split in splits:
        assert split in ('train','dev','test')
        if split=='test':assert (FULL/'lock.json').is_file()
        prefix=FULLD/split;prefix.mkdir(parents=True,exist_ok=True)
        entries=scope_catalog()[split]
        a=perf_counter();records=[]
        for i,row in enumerate(entries):
            records.append(one_piece11(net,head,oc,split,i,row,src))
            if i==0 or (i+1)%16==0:print('scope',split,i+1,len(entries),round(perf_counter()-a,1),flush=True)
        frozen_file(FULLD/(split+'.json'),dict(source=src,items=records))
        print('scope input seal',split,len(records)*len(SCENARIOS)*2,flush=True)
@lru_cache(3)
def summary11(split):
    assert split in ('train','dev','test')
    data=read09(FULLD/f'{split}.json')
    assert data['source']==seal_sources11()and len(data['items'])==len(scope_catalog()[split])
    return data
def site_fields11(split,i,labels=False):
    group=summary11(split)
    start=FULLD/split
    h=start/f'{i:03}.json'
    assert sha09(h)==group['items'][i]
    manifest=read09(h)
    assert manifest['id']==scope_catalog()[split][i]['id']
    p=start/f'{i:03}.npz'
    assert sha09(p)==manifest['data']
    with np.load(p,allow_pickle=False)as f:q=dict(f)
    if not labels:return q
    if split=='test':assert (FULL/'predicted.json').is_file()
    t=start/f'{i:03}-targets.npz'
    assert sha09(t)==manifest['answers']
    with np.load(t,allow_pickle=False)as f:
        assert str(f['digest'])==manifest['rgb']
        return q,json.loads(str(f['scenes'])),f['regions']
if __name__=='__main__':prepare_data11(sys.argv[1:])
