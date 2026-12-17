"""Paired OMR interventions on the same camera. No hand photos, file names, part numbers or answered images as input."""
from alternatives39 import *
from draw32 import assembly32,camera32,raster32,optics32,veil32,save30,load30,NS,cook23
from extra35 import drift35,surroundings35,palette25
from geometry29 import norms28
from sequence37 import lighting37,jpg37,COLOR21
import cv2
FRAME39=S39/'frames'
CONFIG39=FRAME39/'plan.json'
EXAM39=S39/'frozen.json'
VOTE39=S39/'predicted.json'
SYNTH39=dict(seed=3982501,train=['missing','shift','rotate','replace','paint','shift','rotate','replace'],
             dev=['missing','shift','rotate','replace','paint','occluded'],
             test=['missing','shift','rotate','replace','paint','occluded'],
    generation='Camera drawn without the model responses. Sample an available one-part edit with preference for a visible slot. Skip unavailable types. Same background, exposure, material, lens, occluder, noise and codec for normal and changed. An occluded control covers the experiment. Rendered stress test only.',
    visible='Original target pixels outside occlusion >=24, change by 8 RGB intensity levels on at least 10 such pixels and >=8% of these. Also separately record a stricter pointing test at changed evidence. Never count a truly invisible difference as a success.',
    geometry='The erroneous assembly stays in the coordinate system of the nominal. No recentering for the new shape. Only the intended reference and its expected materials go into inference. Examples with swapped shape keep nominal color.')
def protocol39():
    assert read09(MOVE39)==editplan39()
    return dict(move=sha09(MOVE39),schedule=SYNTH39,code=codes24('render39 alternatives39 reserve39 geometry29 extra35 draw32 scatter21 sequence37'))
def path39(z,i):return FRAME39/z/('%04d'%i)
def styles39(z,i):
    rows=readmoves39(z,i);counts=Counter();use=[]
    for j,k in enumerate(SYNTH39[z]):
        if k in rows and counts[k]>=len(rows[k]):continue
        counts[k]+=1;use.append((j,k))
    assert (0,'missing')in use
    return use
def alter39(g,parts,n,after):
    rows=parts.copy();rows[n-1]=after
    m=cook23(rows)
    x=np.ascontiguousarray((m.xyz.astype('d')-g.origin)/g.diameter,dtype='f')
    normals=norms28(x,m.tri)
    assert np.all(np.isfinite(x))and len(normals)==len(m.owner)
    changed=NS(**vars(g))
    changed.x=x;changed.t=m.tri;changed.owner=m.owner;changed.norm=normals;changed.color=g.palette[changed.owner]
    return changed
def select39(alts,area,kind,used,rng):
    if kind in alts:
        options=[(idx,row) for idx,row in enumerate(alts[kind])if idx not in used[kind]]
        assert options
        # Test conditions include difficult presentations even when the target is only partly in view.
        chosen=max(options,key=lambda p:(min(1.,area[p[1]['slot']]/125.)+rng.uniform(0,.38)))
        used[kind].add(chosen[0])
        return chosen[1]
    at=np.flatnonzero(area[1:]>=45)+1
    if not len(at):at=np.array([area[1:].argmax()+1])
    if rng.random()<.45:
        small=at[area[at]<340]
        if len(small):at=small
    return dict(slot=int(rng.choice(at)))
def disorder39(g,parts,ref,r,t,f,kind,candidate,rng):
    n=candidate['slot']
    if kind in ('missing','occluded'):
        return g,raster32(g,r,t,f,[n])
    if kind=='paint':
        diff=np.linalg.norm(COLOR21-g.palette[n],axis=1)
        pool=np.where(diff>112.)[0]
        if not len(pool):pool=np.argsort(-diff)[:3]
        color=COLOR21[rng.choice(pool)]
        other=NS(**vars(g));other.palette=g.palette.copy();other.palette[n]=color;other.color=other.palette[g.owner]
        return other,ref
    moved=alter39(g,parts,n,candidate['after'])
    replacement=raster32(moved,r,t,f)
    # Non-edited surface ownership may change only through the edited part. A few coincident faces can tie.
    unexpected=((replacement.ids!=n)&(ref.ids!=n)&(replacement.ids!=ref.ids))
    assert unexpected.sum()<12
    return moved,replacement
def pair39(orig,row,index,kind,z,alts,done):
    rng=np.random.default_rng(SYNTH39['seed']+int(row['geometry'][6:14],16)*9+41*index)
    mode=str(rng.choice(['front','large','large','angled','back','front','clipped','interior']))
    g=NS(**vars(orig))
    if z=='train'and rng.random()<.27:
        g.palette=palette25(NS(rgb=orig.palette),rng,1)
        g.color=g.palette[g.owner]
    r,t,f=camera32(g,rng,mode)
    ref=raster32(g,r,t,f)
    area=np.bincount(ref.ids.ravel(),minlength=g.count+1)
    candidate=select39(alts,area,kind,done,rng)
    slot=candidate['slot']
    changed,b=disorder39(g,row['part'],ref,r,t,f,kind,candidate,rng)
    seed=int(rng.integers(10,2**31-1))
    style='optical'if rng.random()<.57 else 'shadow'
    def photo(geom,m):
        if style=='optical':return optics32(geom,m,seed)
        return lighting37(geom,r,t,None,m.face,seed)
    pictures=[photo(g,ref),photo(changed,b)]
    if z=='train'and rng.random()<.65:surroundings35(*pictures,ref,b,rng)
    selected=ref.ids==slot
    occlusion='occluded_control'if kind=='occluded'else ('external_partial'if rng.random()<.30 and selected.any()else 'angled')
    cover=veil32(ref,pictures[0],pictures[1],selected,occlusion,rng)>0
    if kind=='occluded':
        # When initially invisible allow exact equality of both images. Otherwise cover every changed pixel.
        assert np.array_equal(*pictures)
    quality=int(rng.integers(58,98))
    a,b_rgb=(jpg37(im,quality)for im in pictures)
    gap=np.abs(a.astype('i2')-b_rgb.astype('i2')).max(2)
    visible=selected&~cover
    evidence=(gap>=8)&visible
    visible_count=int(visible.sum());signal=int(evidence.sum())
    ok=visible_count>=24 and signal>=max(10,.08*visible_count)
    if kind=='occluded':assert not ok and not gap.any()
    summary=dict(slot=slot,kind=kind,mode=mode,style=style,visible=visible_count,signal=signal,
             measurable=bool(ok),equal=not gap.any(),partial=bool(visible_count<.55*selected.sum()),small=visible_count<256)
    # For training only, perturb the nominal camera independently of labels and interventions.
    pose=drift35(r,t,f,rng)
    packed=dict(image=np.stack([a,b_rgb]),truth=ref.ids,cover=np.packbits(cover,axis=1),delta=np.packbits(evidence,axis=1),
      blocked=np.packbits((b.ids==slot)&(ref.ids!=slot),axis=1),ref_color=g.palette,
      camera=r,offset=t,lens=f,perturbed=pose[0],moved=pose[1],initial=pose[2])
    return packed,summary
def run39(z):
    assert z in ['train','dev','test']
    if z=='test':assert EXAM39.exists()
    cv2.setNumThreads(1)
    frozen_file(CONFIG39,protocol39())
    start=perf_counter();store={};total=Counter()
    records=choices39()[z]
    for i,row in enumerate(records):
        dest=path39(z,i);p=dest/'block.json'
        if not p.exists():
            g=assembly32(row);edits=readmoves39(z,i);seen=defaultdict(set)
            generated=[pair39(g,row,j,mode,z,edits,seen)for j,mode in styles39(z,i)]
            arrays,stat=zip(*generated,strict=True)
            values={k:np.stack([q[k]for q in arrays])for k in arrays[0]}
            photos=values.pop('image').reshape(-1,384,384,3)
            order=np.random.default_rng(int(row['geometry'][:8],16)+469).permutation(len(photos))
            digest=save30(dest/'photos.npz',dict(rgb=photos[order]),S39)
            labels=save30(dest/'truth.npz',dict(order=order,**values),S39)
            frozen_file(dest/'labels.json',dict(targets=list(stat),arrays=labels))
            frozen_file(p,dict(assembly=row['geometry'],config=sha09(CONFIG39),photos=digest,n=len(photos),
                    answers=sha09(dest/'labels.json'),edits=sha09(ALT39/(z+'.json'))))
        m=read09(p)
        assert m['config']==sha09(CONFIG39)and m['assembly']==row['geometry']and m['photos']==sha09(dest/'photos.npz')
        assert m['answers']==sha09(dest/'labels.json')and m['edits']==sha09(ALT39/(z+'.json'))
        total['photos']+=m['n']
        if z!='test':
            for case in read09(dest/'labels.json')['targets']:
                k=case['kind'];total[k]+=1;total[k+'_seen']+=int(case['measurable'])
                if case['measurable']:
                    total['small']+=int(case['small']);total['partial']+=int(case['partial'])
        store[str(i)]=sha09(p)
        if not i or(i+1)%30==0:print('synthesized',z,i+1,'/',len(records),total['photos'],round(perf_counter()-start,1),'s',flush=True)
    frozen_file(FRAME39/(z+'.json'),dict(recipe=sha09(CONFIG39),pairs=store,stats=dict(total)))
    print('complete',z,len(records),dict(total),flush=True)
def block39(z,i):
    table=read09(FRAME39/(z+'.json'))
    home=path39(z,i);m=read09(home/'block.json')
    assert table['pairs'][str(i)]==sha09(home/'block.json')and m['config']==sha09(CONFIG39)and m['assembly']==choices39()[z][i]['geometry']
    return m,home
def pictures39(z,i):
    m,home=block39(z,i)
    return load30(home/'photos.npz',m['photos'])['rgb']
def answers39(z,i):
    if z=='test':assert VOTE39.is_file()
    m,home=block39(z,i)
    assert m['answers']==sha09(home/'labels.json')
    h=read09(home/'labels.json')
    return NS(rows=h['targets'],**load30(home/'truth.npz',h['arrays']))
if __name__=='__main__':
    for z in sys.argv[1:]:run39(z)
