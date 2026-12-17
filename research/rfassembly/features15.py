"""One RF-DETR/DINO encoder for query and untextured reference. No training labels in the feature table."""
from pictures15 import *
from lock12 import load12,SEAL12,decision12,torch,runback,nn,F
from rf09 import load9,normalize
from foreground10 import decoder10
FEAT15=S15/'evidence'
def setup15():
    return dict(encoder=sha09(SEAL12),variant=decision12()['chosen'],ref=sha09(REF15/'basis.json'),
       school=sha09(PICTURES15/'basis.json'),source=sha09(A/'features15.py'),policy='Frozen joint RF/DINO. Label-free raw patch and rendered tokens. No conditioned class or step embedding.')
def encoders15():
    net,_,_=load12(decision12()['chosen'])
    fixed,h=load9()
    return net.eval(),h.eval(),fixed.eval(),decoder10().eval()
@torch.no_grad()
def query15(models,pictures,*,controls):
    net,head,old,phone=models
    rows=[]
    for j in range(0,len(pictures),16):
        x=normalize(pictures[j:j+16])
        with torch.autocast('cuda',dtype=torch.bfloat16):
            main=runback(net,x)
            reg=head(x,main)
            row={}
            if controls:
                original=runback(old,x)
                row['previous']=F.avg_pool2d(head(x,original).float().sigmoid(),2)
                row['special']=F.avg_pool2d(phone(x,original).float().sigmoid(),2)
        row.update(token=F.normalize(main.float(),dim=1),color=F.avg_pool2d(x,4),
            unmodified=F.avg_pool2d(reg.float().sigmoid(),2))
        rows.append(row)
    return {k:torch.cat([r[k]for r in rows]).half().cpu().numpy()for k in rows[0]}
@torch.no_grad()
def reference_features15(net,grey):
    # Reference masks come from nominal geometry only. Extract feature keys across 18 unobserved views.
    rgb=np.repeat(np.where(grey>0,grey,140)[:,:,:,None],3,axis=3).astype('u1')
    q=normalize(np.stack([cv2.resize(r,(384,384),interpolation=cv2.INTER_LINEAR)for r in rgb]))
    with torch.autocast('cuda',dtype=torch.bfloat16):h=runback(net,q)
    z=F.normalize(h.float(),dim=1)
    weights=torch.as_tensor(grey!=0,device='cuda').float()[:,None]
    masks=F.interpolate(weights,32,mode='area')
    tk=F.avg_pool2d(z*masks,4)/F.avg_pool2d(masks,4).clamp_min(.015)
    k=F.normalize(tk,dim=1).permute(0,2,3,1).reshape(len(grey),64,256)
    # A flat plate viewed edge-on may fill <21% of every patch. Keep the
    # occupied fragments of such views, never pad with a background key.
    support=F.avg_pool2d(masks,4).flatten(1)
    include=support>(.62*support.amax(1,keepdim=True)).clamp_max(.21)
    assert include.any(1).all()
    return dict(keys=k.half().cpu().numpy(),include=include.cpu().numpy())
def incoming15(name):
    assert LOCK15.exists()
    files=read09(IMG15/'images.json')
    assert files['plan']==sha09(BOOK15)
    datum=[]
    for stem in verified15()['images'][name]:
        key='test/'+name+'/image/'+stem+'.jpg'
        path=dest15(ROWS[key]);assert sha09(path)==files['hashes'][key]
        datum.append(cv2.imread(str(path))[:,:,::-1].copy())
    return np.stack(datum)
def feature_file15(split,i):
    return FEAT15/split/f'{i:03}.npz'
def state15(split):
    ref=sha09(REF15/(split+'.json'))
    photo=sha09(IMG15/'images.json')if split=='test'else sha09(PICTURES15/(split+'.json'))
    return dict(recipe=sha09(FEAT15/'setup.json'),templates=ref,query=photo)
def encode15(models,split,i):
    dest=feature_file15(split,i);stamp=dest.with_suffix('.json')
    origin=state15(split)
    if not stamp.is_file():
        data=incoming15(entities15(split)[i][1])if split=='test'else load_scene15(split,i)['images']
        q=query15(models,data,controls=split!='train')
        q.update(reference_features15(models[0],bank15(split,i)['ref']))
        assert all(np.isfinite(t).all()for t in q.values())
        if dest.exists():
            with np.load(dest,allow_pickle=False)as f:
                for k,v in q.items():np.testing.assert_allclose(v,f[k],rtol=.002,atol=.004)
        else:
            with dest.open('xb')as stream:np.savez(stream,**q)
        frozen_file(stamp,dict(**origin,file=sha09(dest)))
    assert read09(stamp)==dict(**origin,file=sha09(dest))
    return sha09(stamp)
@lru_cache(3)
def encoded15(split):
    if split=='test':assert LOCK15.exists()
    assert read09(FEAT15/'setup.json')==setup15()
    v=read09(FEAT15/(split+'.json'))
    assert v['input']==state15(split)and len(v['items'])==len(entities15(split))
    return v['items']
def bundle15(split,i):
    p=feature_file15(split,i);f=p.with_suffix('.json')
    assert sha09(f)==encoded15(split)[i]and read09(f)==dict(**state15(split),file=sha09(p))
    with np.load(p,allow_pickle=False)as d:return dict(d)
def freeze15(splits):
    torch.set_num_threads(2);cv2.setNumThreads(1)
    frozen_file(FEAT15/'setup.json',setup15())
    models=encoders15()
    for split in splits:
        names=entities15(split)
        (FEAT15/split).mkdir(exist_ok=True)
        tic=perf_counter();ledger=[]
        for i,s in enumerate(names):
            k=encode15(models,split,i);ledger.append(k)
            if i==0 or (i+1)%50==0:print('frozen RF/DINO',split,i+1,len(names),'s',round(perf_counter()-tic,2),flush=True)
        frozen_file(FEAT15/(split+'.json'),dict(items=ledger,input=state15(split)))
        print('features ready',split,len(names),'s',round(perf_counter()-tic,2),flush=True)
if __name__=='__main__':freeze15(sys.argv[1:])
