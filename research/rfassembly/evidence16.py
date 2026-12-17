"""Freeze shared RGB features without ground-truth inputs. Targets are stored separately and only used by losses."""
from scenes16 import *
from train15 import *
CACHE16=S16/'tokens'
FIT16=S16/'fit'
def planencode16():
    return dict(source={n:sha09(A/n)for n in ['features15.py','evidence16.py','scenes16.py']},
        chosen=sha09(SEAL12),previous=sha09(LOCK15),lineage=sha09(A/'checks15.json'),scene=sha09(D16/'basis.json'),
        label_free=['token','unmodified','color','keys','include'])
def path16(split,i):
    assert split in ('train','dev')
    return CACHE16/split/f'{i:03}.npz'
@torch.no_grad()
def encode16(splits):
    torch.set_num_threads(2);cv2.setNumThreads(1)
    assert not LOCK16.exists()
    assert read09(D16/'basis.json')==choices16()
    frozen_file(CACHE16/'plan.json',planencode16())
    models=encoders15();base=sha09(CACHE16/'plan.json')
    for split in splits:
        (CACHE16/split).mkdir(exist_ok=True)
        digest=sha09(D16/(split+'.json'));records=[]
        t=perf_counter()
        for i,(family,code)in enumerate(entities15(split)):
            p=path16(split,i);mark=p.with_suffix('.json')
            prior=feature_file15(split,i)
            tag=dict(old=sha09(prior),new=digest,code=base)
            if not mark.is_file():
                r=scene16(split,i)
                raw=query15(models,r['images'],controls=False)
                b=bundle15(split,i)
                for field in ('keys','include'):raw[field]=b[field]
                assert set(raw)==set(planencode16()['label_free'])
                assert all(np.isfinite(z).all()for z in raw.values())
                if p.exists():
                    with np.load(p,allow_pickle=False)as db:
                        for k,v in raw.items():np.testing.assert_allclose(v,db[k],atol=.004,rtol=.002)
                else:
                    with p.open('xb')as w:np.savez(w,**raw)
                frozen_file(mark,dict(source=tag,hash=sha09(p)))
            assert read09(mark)==dict(source=tag,hash=sha09(p))
            records.append(sha09(mark))
            if i==0 or (i+1)%40==0:print('encode',split,i+1,round(perf_counter()-t,1),flush=True)
        frozen_file(CACHE16/(split+'.json'),dict(plan=base,source=digest,items=records))
        print('checked',split,len(records),round(perf_counter()-t,1),flush=True)
def evidence16(split,i):
    t=read09(CACHE16/(split+'.json'))
    assert t['plan']==sha09(CACHE16/'plan.json')and t['source']==sha09(D16/(split+'.json'))
    path=path16(split,i)
    stamp=path.with_suffix('.json')
    assert sha09(stamp)==t['items'][i]and read09(stamp)['hash']==sha09(path)
    with np.load(path,allow_pickle=False)as data:return dict(data)
def join16(split):
    assert read09(CACHE16/'plan.json')==planencode16()
    counts=read09(D16/(split+'.json'))['total'];first=evidence16(split,0)
    n=counts['images'];steps=counts['requests']
    d={};entities=entities15(split)
    for k,v in first.items():
        if k in ('keys','include'):shape=(len(entities),*v.shape)
        else:shape=(n,*v.shape[1:])
        d[k]=torch.empty(shape,dtype=torch.from_numpy(v).dtype,device='cuda')
    d['truth']=torch.empty((steps,3,96,96),device='cuda',dtype=torch.uint8)
    i0=0;q0=0;idx=[];req=[];cats=[];domains=[];target=[];origin=[]
    for i,(family,num)in enumerate(entities):
        p=scene16(split,i);r=evidence16(split,i)
        count=len(p['images']);length=len(p['masks'])
        for k,a in r.items():
            if k in ('keys','include'):d[k][i].copy_(torch.from_numpy(a))
            else:d[k][i0:i0+count].copy_(torch.from_numpy(a))
        d['truth'][q0:q0+length].copy_(torch.from_numpy(p['masks']))
        idx.extend((p['source']+i0).tolist());req.extend(p['request'].tolist())
        cats.extend(p['tags'].tolist());domains.extend([family]*length)
        target.extend([i]*length);origin.extend(list(p['source']))
        i0+=count;q0+=length
    assert i0==n and q0==len(idx)==steps
    d['index']=torch.as_tensor(idx,dtype=torch.long,device='cuda')
    d['request']=torch.as_tensor(req,dtype=torch.long,device='cuda')
    return d,dict(condition=np.array(cats),domain=np.array(domains),group=np.array(target),raw=np.array(origin))
if __name__=='__main__':encode16(sys.argv[1:])
