"""Recompute camera pose for training, development and sealed audit sets. No ground truth enters registration."""
from refine09 import *
from evidence09 import geo_pack,metadata,encode9,aligned_intact
from data09 import names9
from align09 import load9
from time import perf_counter
def knownkey(name):
    if name.startswith('parts-'):
        p,s,num=name.split('-')
        return read09(D9/f'mesh-{s}.json')[int(num)]['key']
@torch.no_grad()
def visible_fit(model,x,oc):
    layer=[];angles=[];value=[];ids=[]
    for i in range(0,len(x),10):
        h,p,v,_=model.fit_visible(x[i:i+10],oc[i:i+10])
        layer.append(h);angles.append(p);value.append(v)
        if model.instance is not None:ids.append(model.owner(p[:,0]))
    return torch.cat(layer),torch.cat(angles),torch.cat(value),None if not ids else torch.cat(ids)
def pack9(name,obs,cover,keys):
    out=[None]*len(obs)
    for cat in sorted(set(keys)):
        ix=[i for i,r in enumerate(keys) if r==cat]
        model=VisibleViews(cat)
        layers,p,v,owner=visible_fit(model,obs[ix],cover[ix])
        if owner is None:owner=torch.zeros_like(obs[ix,0],dtype=torch.long)
        for i,g in enumerate(ix):
            out[g]=layers[i],p[i],v[i],owner[i]
    L,P,V,I=map(torch.stack,zip(*out))
    result=dict(obs=obs.cpu().numpy().astype('f2'),layers=L.cpu().numpy().astype('f2'),p=P.cpu().numpy(),v=V.cpu().numpy(),ids=I.cpu().numpy().astype('uint8'),cover=cover.cpu().numpy().astype('f2'))
    assert all(np.isfinite(v).all() for v in result.values())
    with (D9/f'visible-{name}.npz').open('xb') as f:np.savez(f,**result)
    return V[:,0].cpu().numpy()
def rerun(name,oc):
    if (D9/f'visible-{name}.npz').exists():return
    t0=perf_counter()
    obs,old,before=geo_pack(name)
    groups=[knownkey(name)]*len(obs) if name.startswith('parts-') else [r['category'] for r in metadata(name)[0]]
    keep=screen(oc,obs)
    after=pack9(name,obs,keep,groups)
    if not name.startswith('parts-') or int(name.split('-')[-1])%5==0:
        print(name,len(obs),round(float(before[:,0].mean()),4),round(float(after.mean()),4),round(perf_counter()-t0,2),flush=True)
def load_reg(name):
    with np.load(D9/f'visible-{name}.npz',allow_pickle=False) as f:
        return {k:gpu9(f[k]) if k!='ids' else f[k] for k in f.files}
def register(split):
    if split=='test':assert (D9/'sealed.json').exists()
    torch.set_num_threads(2)
    oc=load_oc()
    for arm in ['real','pair','pose']:
        for name in names9(split,arm):rerun(name,oc)
if __name__=='__main__':
    for split in ['dev','train']:register(split)
