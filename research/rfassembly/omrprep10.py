"""Cache predictions, pose and allowed CAD observations in one stream, evaluator-only targets in another."""
from omrcamera10 import *
from smallscore10 import capture10,lock_small,load9,load_oc,torch,F,gpu,slots,networks,score_slots,decision
from under09 import resample_layers
from time import perf_counter
OBS=O/'observations'
SCORE=O/'evidence'
def check_condition():
    return dict(source=sha09(BANK),parent=lock_small(),code={k:sha09(A/k)for k in ('omrcamera10.py','omrprep10.py')})
def pack_controls(a,d,s,legal,t):
    return {label:decision(d,a,q,t) for label,q in [('full10',s),('stage10',s.masked_fill(~legal[None,:],-32.))]}
@torch.no_grad()
def observe_panel(a,images,rows,scope,width=4):
    assert 1<=len(scope)<=width and 0 not in scope and max(scope)<=len(rows)
    nets,t,w=networks()
    d=slots(a)
    s=score_slots(d,nets,w)
    active=gpu([j in scope for j in range(1,len(rows)+1)])
    baseline=pack_controls(a,d,s,active,t)
    ix=gpu(scope)-1
    idx=gpu(np.int32(a['ids']))
    pal=np.float32([[0,0,0]]+[library()[2][str(r['color'])]for r in rows])
    fr=[];ba=[]
    for i in range(0,len(images),12):
        z=slice(i,i+12)
        p,q,check=resample_layers(gpu(a['top'][z]),gpu(pal),gpu(a['obs'][z]).float(),gpu(a['occ'][z]).float())
        assert torch.equal(check.long(),idx[z].long())
        fr.append(p);ba.append(q)
    surface=torch.cat([torch.cat(fr),torch.cat(ba),gpu(a['obs'][:,:1]).float(),gpu(a['occ']).float()],1)
    # Preserve unnormalized image colors and the local upper/lower evidence. No ground truth information.
    surf=(F.avg_pool2d(surface,2).clip(0,1)*255).round().byte()
    remap=torch.zeros(len(rows)+1,dtype=torch.uint8,device='cuda')
    remap[ix+1]=torch.arange(1,len(scope)+1,device='cuda',dtype=torch.uint8)
    def resize_features(a0):
        more=width-len(scope);f=a0[:,ix]
        return F.pad(f,(0,more)if f.ndim==2 else(0,0,0,more))
    more=width-len(scope)
    targets=np.tile(np.pad(np.int32(scope),(0,more)),(len(images),1))
    h=gpu(np.stack([a['z'],a['gain']],1)).half()
    f=resize_features(d['x'])
    norm=f.abs().max()
    assert torch.isfinite(norm)
    features=dict(
        im=np.stack([cv2.resize(im,(192,192),interpolation=cv2.INTER_AREA)for im in images]),
        surface=surf.cpu().numpy(),field=h.cpu().numpy(),site=remap[idx].cpu().numpy(),obs=f.cpu().numpy(),
        valid=resize_features(d['ok']).cpu().numpy(),old=resize_features(s).cpu().numpy(),
        ids=targets,usable=d['usable'].cpu().numpy(),flag=d['flag'].cpu().numpy())
    assert np.isfinite(features['obs']).all() and np.isfinite(features['field']).all()
    return features,baseline
def pack_product(net,head,oc,split,index,row):
    key='nominal-'+row['id'];folder=OBS/split
    mark=folder/f'{index:03}.json'
    cached=folder/f'{index:03}.npz';truth=folder/f'{index:03}-answers.npz'
    if mark.is_file():
        prev=read09(mark)
        assert prev['protocol']==sha09(OBS/'begin.json') and prev['key']==key
        assert prev['data']==sha09(cached) and prev['targets']==sha09(truth)
        return [key,sha09(mark)]
    mesh=mesh_of(row['part'],row['geometry'])
    rgb,meta,mask=scene_set(row,mesh,split,index)
    # No ground truth mask, camera or removal index after this point in the forecasting path.
    trial_hash=hashlib.sha256(b''.join(im.tobytes()for im in rgb)).hexdigest()
    if not truth.exists():
        with truth.open('xb')as f:np.savez_compressed(f,meta=json.dumps(meta),target=mask,rgb=trial_hash)
    inputs=[];records=[]
    with adapted(key,mesh):
        for i in range(0,len(rgb),30):
            images=rgb[i:i+30]
            pack=capture10(net,head,oc,key,images)
            fields,early=observe_panel(pack,images,row['part'],row['add'])
            inputs.append(fields)
            records.append(early)
    out={k:np.concatenate([d[k]for d in inputs])for k in inputs[0]}
    initial={k:{s:sum((a[k][s]for a in records),[])for s in records[0][k]}for k in records[0]}
    if not cached.is_file():
        with cached.open('xb')as f:np.savez(f,**out)
    else:
        with np.load(cached,allow_pickle=False)as fields:
            for k,x in out.items():np.testing.assert_allclose(x,fields[k],rtol=.001,atol=.002)
    frozen_file(mark,dict(protocol=sha09(OBS/'begin.json'),key=key,rgb=trial_hash,n=len(rgb),
                    data=sha09(cached),targets=sha09(truth),baseline=initial))
    return [key,sha09(mark)]
def prepare(splits):
    cv2.setNumThreads(1);torch.set_num_threads(2)
    frozen_file(OBS/'begin.json',check_condition())
    net,head=load9();oc=load_oc()
    for split in splits:
        assert split in OPT['size']
        if split=='test':assert (SCORE/'locked.json').exists()
        folder=OBS/split;folder.mkdir(parents=True,exist_ok=True)
        start=perf_counter();done=[]
        for i,r in enumerate(segments()[split]):
            done.append(pack_product(net,head,oc,split,i,r))
            if i==0 or (i+1)%10==0:print('OMR observations',split,i+1,len(segments()[split]),round(perf_counter()-start,1),flush=True)
        frozen_file(OBS/(split+'.json'),dict(plan=sha09(OBS/'begin.json'),records=done))
        print('sealed features',split,len(done)*len(KINDS)*2,flush=True)
@lru_cache(3)
def manifest(split):
    assert read09(OBS/'begin.json')==check_condition()
    m=read09(OBS/(split+'.json'))
    assert m['plan']==sha09(OBS/'begin.json')
    assert len(m['records'])==OPT['size'][split]
    return m['records']
def get_fields(split,i,targets=False):
    folder=OBS/split
    r=manifest(split)[i]
    mark=folder/f'{i:03}.json'
    assert sha09(mark)==r[1]
    info=read09(mark)
    assert info['key']==r[0]
    path=folder/f'{i:03}.npz'
    assert sha09(path)==info['data']
    with np.load(path,allow_pickle=False)as f:fields=dict(f)
    if not targets:return fields,info
    if split=='test':assert (SCORE/'predictions.json').is_file()
    truth=folder/f'{i:03}-answers.npz'
    assert sha09(truth)==info['targets']
    with np.load(truth,allow_pickle=False)as f:
        assert str(f['rgb'])==info['rgb']
        return fields,info,json.loads(str(f['meta'])),np.unpackbits(f['target'],axis=2)
if __name__=='__main__':prepare(sys.argv[1:])
