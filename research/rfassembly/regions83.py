"""Extract RF/DINO observation fields for one frame at a time.
Training uses perturbed shared cameras. Development and tests fit each camera independently.
Test input consists only of nominal, unmodified OMR CAD and shuffled RGBs."""
from audit82 import *
from regions39 import packcrop35,poolcrop35,teaching39,init38,latest28,many28,fit38,details38
from concurrent.futures import ThreadPoolExecutor
import time
H=P/'v83'
REG=H/'regions'
def extract83(row,images,fields,q):
    g=assembly32(row);out=[]
    for j,image in enumerate(images):
        col=int(q.order[j]);pair=col//2
        g.palette=q.ref_color[pair];g.color=g.palette[g.owner]
        pose=[a[pair]for a in (q.perturbed,q.moved,q.initial)]
        item=packcrop35(g,image,fields[j],*pose)
        k=q.rows[pair]['kind']
        # A covered positive-control image still contains the correct part, unlike a removal.
        # On its clean twin there is no occlusion. For both frames the change target is zero.
        if k=='covered':
            alt=NS(**vars(q));alt.order=q.order.copy();alt.order[j]=pair*2
            if col%2==0:
                alt.cover=q.cover.copy();alt.cover[pair].fill(0)
            labels=teaching39(item,alt,j)
            assert not np.any(labels['positive'])and not (labels['gold']==2).any()
        else:labels=teaching39(item,q,j)
        item.update(labels);out.append(item)
    data=poolcrop35(out)
    data['paired']=np.argsort(q.order).reshape(-1,2)
    lengths=data['lengths'][data['paired']]
    assert np.array_equal(lengths[:,0],lengths[:,1])and np.min(lengths)>0
    return data
def prepare83(z):
    assert z in SPLITS
    if z=='test':assert (H/'locked.json').exists()
    init82();init38()
    vision=latest28()
    start=perf_counter();entries={};stats=Counter()
    design=dict(audit=sha09(index82(z)),code=codes24('regions83 audit82 regions39 crops35 surface38 expected38'),
                input='base camera and fields unchanged; independent views for evaluation, perturbed reference for training; nominal OMR colors only at dev/test')
    frozen_file(REG/z/'design.json',design)
    pool=ThreadPoolExecutor(2)
    pending=[]
    def encode(p,data):
        return save82(p,data)
    def settle(item):
        ix,task,meta,counts=item
        digest=task.result()
        rec=dict(blob=digest,counts=counts,spec=sha09(REG/z/'design.json'))
        frozen_file(meta,rec)
        entries[str(ix)]=sha09(meta)
    for i,row in enumerate(choices39()[z]):
        dest=REG/z/('%04d.npz'%i);meta=dest.with_suffix('.json')
        if meta.exists():
            rec=read09(meta)
            assert rec['spec']==sha09(REG/z/'design.json') and rec['blob']==sha09(dest)
            counts=rec['counts'];entries[str(i)]=sha09(meta)
        else:
            rgb=rgb82(z,i)
            obs=many28(vision,rgb)
            if z=='train':data=extract83(row,rgb,obs['combined'],answers82(z,i))
            else:
                g=assembly32(row)
                pose=fit38(g,rgb,obs)
                data=details38(g,rgb,obs['combined'],pose)
                assert not set(data)&{'gold','positive','weight','paired'}
            counts=dict(images=len(rgb),sites=len(data['area']),small=int((data['area']<256).sum()))
            if z=='train':counts.update(positives=int(data['positive'].sum()),covered=int((data['gold']==3).sum()))
            pending.append((i,pool.submit(encode,dest,data),meta,counts))
            if len(pending)>=3:settle(pending.pop(0))
        stats.update(counts)
        if i%12==0:print('project',z,i+1,stats['images'],stats['sites'],round(perf_counter()-start,1),'s',flush=True)
    for unit in pending:settle(unit)
    pool.shutdown()
    assert stats['images']==sealed82(z)['stats']['photos']
    frozen_file(REG/(z+'.json'),dict(code=design,stats=dict(stats),entries=entries))
    print('regions ready',z,dict(stats),flush=True)
@lru_cache(3)
def plan83(z):
    return read09(REG/(z+'.json'))
def get83(z,i):
    assert z!='test'or (H/'locked.json').exists()
    p=REG/z/('%04d.npz'%i);meta=p.with_suffix('.json')
    assert sha09(meta)==plan83(z)['entries'][str(i)]
    return load30(p,read09(meta)['blob'])
if __name__=='__main__':
    for split in sys.argv[1:]:
        if split.startswith('audit-'):
            z=split[6:]
            t=time.monotonic()
            while not (WORLD/('initial-'+z+'.json')).exists():
                assert time.monotonic()-t<600
                time.sleep(2)
            audit82(z)
        else:prepare83(split)
