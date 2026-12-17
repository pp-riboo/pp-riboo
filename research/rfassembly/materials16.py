"""Nominal parts of other assemblies make distractors. Never cut a part from a physical test photo."""
from fresh16 import *
from pictures15 import *
PREP16=S16/'prepare'
BANK16=S16/'loose'
def setup16():
    return dict(code=sha09(A/'materials16.py'),fixed=sha09(BOOK15),pools=sha09(BK12),
       previous={s:sha09(REF15/(s+'.json'))for s in ['train','dev']},
       split='Use only the corresponding v12 geometry pool. Each foreground and its backdrop come from the same split.')
def single16(split):
    out=BANK16/(split+'.npz')
    assert split in ('train','dev')
    if not out.is_file():
        rng=np.random.default_rng(PLAN16['seed']+int(split=='dev'))
        samples=[];numbers=[];parts=[]
        for j,(kind,k)in enumerate(entities15(split)):
            if kind!='omr':continue
            tri,owners,pal=mesh15(split,j)
            nominal=groups12()[split][k]['part']
            candidates=np.unique(owners)
            for key in rng.choice(candidates,size=min(5,len(candidates)),replace=False):
                rows=tri[owners==key].copy()
                world=rows.reshape(-1,3)
                scale=np.linalg.norm(np.ptp(world,axis=0))
                rows=(rows-(world.min(0)+world.max(0))*.5)/scale
                sub=(rows,np.full(len(rows),key,'i'),pal)
                ang=[rng.uniform(-180,180),rng.uniform(-56,65),rng.uniform(-30,30)]
                img=view15(sub,ang,112,rng.uniform(1.86,4.5),None,True)
                if (img[:,:,0]!=0).sum()<140:continue
                samples.append(img);numbers.append(j);parts.append(nominal[int(key)-1]['design'])
            if j%80==0:print('loose',j,len(samples),flush=True)
        with out.open('xb')as f:np.savez(f,image=np.stack(samples),src=np.int32(numbers),part=np.array(parts))
    with np.load(out,allow_pickle=False)as f:
        stats=dict(images=len(f['src']),assemblies=len(set(f['src'])),designs=len(set(f['part'])))
        assert np.all(f['image'].shape[1:]==(112,112,3))
    frozen_file(BANK16/(split+'.json'),dict(origin=sha09(BANK16/'setup.json'),output=sha09(out),stats=stats))
    print(split,stats)
def read_single16(split):
    info=read09(BANK16/(split+'.json'))
    assert info['origin']==sha09(BANK16/'setup.json')and read09(BANK16/'setup.json')==setup16()
    out=BANK16/(split+'.npz')
    assert sha09(out)==info['output']
    with np.load(out,allow_pickle=False)as f:return [tight15(im,im[:,:,0]!=0)for im in f['image']]
def photos16(split,i):
    assert split in ['train','dev']
    kind,n=entities15(split)[i]
    assert kind=='scan'
    for stem in frame_names(n):yield rgb(n,stem),score_mask(n,stem)>0
    for stem in selection16()[split][n]:
        yield field16(split,n,stem,'image'),field16(split,n,stem,'mask')
def resource16(split):
    data={};original={}
    for i,(kind,n)in enumerate(entities15(split)):
        if kind=='scan':
            items=list(photos16(split,i));original[i]=items
            data[i]=[tight15(rgb,mask)for rgb,mask in items]
        else:
            raw=bank15(split,i)['renders']
            data[i]=[tight15(r,r[:,:,0]>0)for r in raw]
    return original,data,read_single16(split)
if __name__=='__main__':
    cv2.setNumThreads(1)
    assert not LOCK16.exists()
    frozen_file(BANK16/'setup.json',setup16())
    for s in ('dev','train'):single16(s)
