"""Load only anonymous inputs. Supervision and inference features live in separate files."""
import torch
from torch.nn import functional as F
from sources09 import D9,read09,np
def names9(split,arm):
    if split=='test':assert (D9/'sealed.json').exists()
    if arm=='real':return [split]+([split+'plus'] if split!='test' else [])
    if arm=='pair':return [split+'-partial']
    assert arm in ('pose','fixed')
    return [f'parts-{split}-{i:02}'+('-fixed' if arm=='fixed' else '') for i in range(len(read09(D9/f'mesh-{split}.json')))]
def features9(name):
    with np.load(D9/(name+'-feat.npz'),allow_pickle=False) as z:
        return torch.from_numpy(z['x']).cuda(),z['ids']
def targets9(name,arm):
    from evidence09 import metadata
    meta,g,b,f=metadata(name.removesuffix('-fixed'))
    for i,r in enumerate(meta):
        r.update(arm=arm,file=name,index=i)
    targets=torch.tensor(np.stack([g,b,f],1),device='cuda',dtype=torch.float)
    target=F.avg_pool2d(targets,2)
    return meta,target
def loadset(split,arms=('real','pair','pose','fixed')):
    xx=[];yy=[];info=[];owner={}
    for arm in arms:
        for name in names9(split,arm):
            x,ids=features9(name)
            meta,y=targets9(name,arm)
            assert len(meta)==len(x)==len(y)
            xx.append(x);yy.append(y);info.extend(meta)
            if len(ids):owner[name]=ids
    X,Y=torch.cat(xx),torch.cat(yy)
    valid=torch.tensor([r['kind']!='hidden' and r['label']==1 for r in info],device='cuda')
    assert ((Y[:,0].amax((1,2))>0)==valid).all()
    return dict(x=X,y=Y,rows=info,owners=owner,m=valid)
def select09(rows,**conditions):
    ok=lambda r:all(r[k]==v if not isinstance(v,(tuple,list,set)) else r[k] in v for k,v in conditions.items())
    return np.array([i for i,r in enumerate(rows) if ok(r)],dtype=np.int64)
def trainpool(data):
    rows=data['rows']
    sel=lambda **kw:torch.as_tensor(select09(rows,**kw),device='cuda')
    out={0:sel(arm='real',label=0),1:sel(arm='real',label=1),2:sel(arm='real',label=2)}
    for mode in ('pair','pose','fixed'):
        if not any(r['arm']==mode for r in rows):continue
        out[mode]=sel(arm=mode,label=0,kind=['partial','crop','clear'])
        for i in out[mode].tolist():
            assert rows[i+1]['label']==1 and rows[i]['pair']==rows[i+1]['pair'] and rows[i]['kind']==rows[i+1]['kind']
        if mode!='pair':out[mode+'hidden']=sel(arm=mode,kind='hidden',label=0)
    return out
if __name__=='__main__':
    for split in ['dev','train']:
        d=loadset(split)
        print(split,d['x'].shape,d['m'].sum().item(),{k:len(v) for k,v in trainpool(d).items()})
        print('gt pixels',d['y'][d['m'],0].sum((1,2)).quantile(torch.tensor([0.,.1,.5,.9,1.],device='cuda')).cpu().tolist())
