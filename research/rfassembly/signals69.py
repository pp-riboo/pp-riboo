"""Cache the two frozen foreground estimates. Public sources only, no user-pixel persistence."""
from focus67 import *
from inspect47 import read47
D=P/'v69'
@torch.inference_mode()
def maps(engine,arr):
    a=pred28(engine.vision,image28(arr),True).cpu().numpy()
    b=field67(engine,arr)
    return [np.dstack([cv2.resize(m,(192,192),interpolation=cv2.INTER_LINEAR)for m in [*base[:5],*t]]).astype('f2')for base,t in zip(a,b)]
def run():
    e=vision()
    start=time.perf_counter()
    for group in ['dev','public']:
        if group=='dev':
            data=open_data('dev')
            pairs=[(f'd{j:04}',v[:,:,:3])for j,v in enumerate(data)]
        else:pairs=[(k,read47(rawpic(k))[0])for k in review_keys()]
        fingerprint={k:sha(a.tobytes())for k,a in pairs}
        save(D/'signals'/(group+'.json'),dict(code=src('signals69','focus67','target67'),model=filehash(S/'target/check.json'),inputs=fingerprint))
        for j in range(0,len(pairs),12):
            batch=pairs[j:j+12]
            dest=D/'signals'/group/(str(j)+'.npz')
            if not dest.exists():
                layers=maps(e,np.stack([v for k,v in batch]))
                archive(dest,**{k:f for (k,_),f in zip(batch,layers)})
        print(group,len(pairs),'in',round(time.perf_counter()-start),'s',flush=True)
def saved(group):
    data={}
    for f in (D/'signals'/group).glob('*.npz'):
        with np.load(f,allow_pickle=False)as x:
            for k in x.files:data[k]=x[k]
    assert set(data)==set(rd(D/'signals'/(group+'.json'))['inputs'])
    return data
if __name__=='__main__':run()
