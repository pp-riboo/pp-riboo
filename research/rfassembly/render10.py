"""One missing instance with matched controls. All conditions are simulated, including photo backgrounds."""
from connected10 import *
from layercase09 import surface,card,intervention,independent,mobile,trials9,L9
from layercase09 import torch,load9,load_oc,analyze_assembly,layers9,under_fields,heads9,heat9,chosen_layer,owner_scores
from functools import lru_cache
import time,sys
@lru_cache(3)
def backgrounds(split):
    return mobile({'train':'train','dev':'selection','test':'calibration'}[split])[1]
def synthetic10(split,ix,key):
    if split=='replay':
        assert (U/'model-lock.json').exists()
        k,photos,rows=trials9(ix)
        assert key==k and hashlib.sha256(b''.join(a.tobytes()for a in photos)).hexdigest()==read09(L9/f'response-{ix:02}.json')['digest']
        return photos,rows
    seed=120391+dict(train=0,dev=300001,test=781125)[split]+ix*1831
    rng=np.random.default_rng(seed)
    bgset=backgrounds(split)
    n=12 if split!='test' else (24 if ix<4 else 10)
    mesh=mesh_pixels(key);palette=mesh[2];pix=[];rows=[]
    for i in range(n):
        normal,missing,target,_=surface(mesh,rng)
        gt=normal[:,:,0]==target
        below=float((missing[:,:,0][gt]>0).mean())
        if i%3==0:
            bg=rng.uniform(52,215,(1,1,3))+cv2.resize(rng.normal(0,12,(5,5,3)),(384,384))
        else:
            bg=cv2.resize(bgset[int(rng.integers(len(bgset)))].astype('f'),(384,384),interpolation=3)
        noise=rng.normal(0,rng.uniform(1.,5.),(384,384,3)).astype('f')
        bright=rng.uniform(.76,1.24,3).astype('f')
        q=[card(mat,palette,noise,bg,bright) for mat in (normal,missing)]
        if i%3==2:
            gamma=rng.uniform(.84,1.26)
            q=[np.uint8(255*(np.clip(a/255.,0,1)**gamma))for a in q]
        modes=['clear','partial','crop','hidden','random']
        if split=='train':
            modes=['clear','partial' if i%2 else 'crop']
            if i in (1,7):modes.append('hidden')
            if i in (4,8):modes.append('random')
        for k,mode in enumerate(modes):
            p=seed+37*i+3*k
            if mode=='random':
                im,t,_,frac=independent(q,gt,'crop' if (i+ix)%2 else 'partial',p)
            else:im,t,_,frac=intervention(q,gt,mode,p)
            for y in (0,1):
                pix.append(im[y])
                rows.append(dict(mode=mode,label=y,slot=target,design=str(from_source(key)[0][target-1][2]),key=key,scene=i,
                    fraction=frac,backed_fraction=below,ground=t*y))
    return pix,rows
def key_list(split):
    return small_keys('test')[:4] if split=='replay'else small_keys(split)
@torch.no_grad()
def capture10(net,head,oc,key,ims):
    # The pose and support are inferred from the RGB and nominal model alone.
    x,obs,occ,layer,pose,ids=analyze_assembly(net,head,oc,key,ims)
    z=heat9(heads9(),x)[:,0]
    top=layers9(key,pose[:,0])
    owner=under_fields(key,x,obs,occ,top,z)
    models,cut=chosen_layer()
    base=owner_scores(models,owner)
    # Store geometry, pixel evidence and forecasts but no scenario, part number or label as a model feature.
    return dict(desc=owner['x'].float().cpu().numpy(),valid=owner['valid'].cpu().numpy(),
        raw=owner['raw'].cpu().numpy(),prev=base.cpu().numpy(),cut=np.float32(cut),ids=owner['ids'].cpu().numpy().astype('u1'),
        gain=owner['gain'].half().cpu().numpy(),z=z.half().cpu().numpy(),
        obs=obs.half().cpu().numpy(),occ=occ.half().cpu().numpy(),top=top,
        pose=pose.cpu().numpy(),heat_input=x[:,[0,1,2,3,8,14,18,20,26,31,32,33,35,37,43,46,48,52,53,54,55,56,59,60,61,62,63]].half().cpu().numpy())
def process_one(net,head,oc,split,i,key):
    f=U/split/f'{i:03}.npz'
    if not f.exists():
        images,lab=synthetic10(split,i,key)
        groups=[]
        for j in range(0,len(images),60):groups.append(capture10(net,head,oc,key,images[j:j+60]))
        val={k:np.concatenate([d[k] for d in groups]) if k!='cut' else groups[0]['cut']for k in groups[0]}
        assert np.isfinite(val['desc']).all()
        assert all(m['label']==j%2 for j,m in enumerate(lab))
        # Separate grading information. For audit runs this is only loaded after predictions are fixed.
        gt=U/split/f'{i:03}-grade.npz'
        if not gt.exists():
            with gt.open('xb')as out:np.savez_compressed(out,truth=np.packbits(np.stack([q['ground']for q in lab]),axis=2),
                details=json.dumps([{k:a for k,a in row.items()if k!='ground'} for row in lab],default=lambda a:a.item()))
        digest=hashlib.sha256(b''.join(img.tobytes()for img in images)).hexdigest()
        with f.open('xb')as out:np.savez(out,rgb_digest=digest,**val)
    with np.load(f,allow_pickle=False)as a: n=len(a['valid'])
    return [key,i,sha09(f),n]
def render_set(split,net,head,oc):
    entries=key_list(split)
    folder=U/split;folder.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter()
    records=[]
    for i,key in enumerate(entries):
        rec=process_one(net,head,oc,split,i,key)
        records.append(rec)
        if i%8==0:print('paired RGB',split,i+1,len(entries),rec[-1],round(time.perf_counter()-start,1),flush=True)
    frozen_file(U/(split+'-data.json'),dict(code=sha09(A/'render10.py'),source=sha09(U/'groups.json'),items=records))
    print('complete',split,len(records),sum(t[-1] for t in records),flush=True)
def recs10(split):
    log=read09(U/(split+'-data.json'))
    assert log['code']==sha09(A/'render10.py')and log['source']==sha09(U/'groups.json')
    return log['items']
def sample10(split,k):
    entry=recs10(split)[k]
    assert entry[1]==k
    f=U/split/f'{k:03}.npz'
    assert sha09(f)==entry[2]
    return np.load(f,allow_pickle=False)
def truth10(split,k):
    if split not in ('train','dev'):assert (U/(split+'-scored.json')).is_file()
    with np.load(U/split/f'{k:03}-grade.npz',allow_pickle=False)as g:
        return json.loads(str(g['details'])),np.unpackbits(g['truth'],axis=2)
if __name__=='__main__':
    cv2.setNumThreads(1);torch.set_num_threads(2)
    net,head=load9();oc=load_oc()
    for split in sys.argv[1:]:render_set(split,net,head,oc)
