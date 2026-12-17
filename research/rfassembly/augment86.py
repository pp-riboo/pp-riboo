"""Camera-stress bank for mobile. No independent test stages and no source thumbnails stored."""
from more85 import *
STRESS=P/'v86/handheld'
CFG86=dict(seed=861316,training={'missing':22,'shift':6,'rotate':5,'replace':5,'covered':7,'paint':3},
          development={'missing':9,'shift':3,'rotate':3,'replace':3,'covered':4,'paint':2},
          capture='Within-pair common illumination, local glare, defocus and white balance. Real-shot calibration remains separate. Keep small, occluded and partially visible candidates and failed camera fits. Mobile teacher, foreground, part readout use no ground truth.',
          rule='Only mobile train/development partitions. Reserve hold and external. No personal inputs. Test mobile camera against unchanged geometry and enforce stage correspondence.')
def glare86(rgb,seed,z):
    rng=np.random.default_rng(seed)
    yy,xx=np.mgrid[:384,:384].astype('f')/384
    a,b,c,d=rng.uniform(-1,1,4)
    lo,hi=(.73,1.28) if z=='train'else (.71,1.31)
    env=rng.uniform(lo,hi)*rng.uniform(.89,1.11,3).astype('f')
    x0,y0=rng.uniform(.05,.95,2)
    x=np.float32(rgb)/255
    v=1.+.15*(a*(xx-.5)+b*(yy-.5))+.11*c*np.tanh(20*(xx*.35+yy-.4-.15*d))
    x=(x*env*v[:,:,None]).clip(0,1)**rng.uniform(.74,1.26)
    bloom=rng.uniform(.01,.33)*np.exp(-rng.uniform(18,110)*((xx-x0)**2+(yy-y0)**2))
    x+=(1.-x)*bloom[:,:,None]
    sig=rng.uniform(.22,1.13)
    x=cv2.GaussianBlur(np.float32(x),(5,5),sig)
    x+=rng.normal(0,rng.uniform(.001,.019),x.shape).astype('f')
    return jpg37((x*255).round().clip(0,255).astype('u1'),int(rng.integers(66,97)))
def stressitem(key):
    z=zone84(key);assert z in ('train','dev')
    path=STRESS/z/(key+'.npz')
    if path.exists():
        with np.load(path,allow_pickle=False) as d:return key,filehash(path),d['classes'].tolist()
    entry=shape84(key);seed=CFG86['seed']+475*stages84().index(key)
    rng=np.random.default_rng(seed)
    rows=layout37(key)['rows'];g=assembly32(dict(part=rows));g.rows=rows
    assert [q['part']for q in rows]==entry.design[1:]
    g.added=entry.added[~entry.skip]
    proposals=options85(g,rng)if len(g.added)else{}
    proposals['missing']=[dict(slot=int(i))for i in g.added]
    engine=Phone85()
    records=[]
    for k,n in CFG86['training'if z=='train'else'development'].items():
        if not proposals.get(k)or g.count<2:continue
        for j in range(n):
            pair=scene85(g,rng,k,proposals[k])
            if pair is None:continue
            both,aim,slot=pair
            ii=int(rng.integers(1,2**31-1));frames=[];overlap=[]
            for image in both:
                q,ids=engine.raw(key,glare86(image,ii,z))
                overlap.append(iou84(aim,ids[0]==slot));frames.append(q)
            sample={m:np.stack([f[m]for f in frames])for m in frames[0]}
            sample.update(iou=np.float32(overlap),target=np.int32(np.where(entry.added==slot)[0][0]),slot=np.int32(slot),
                skip=entry.skip,classes=np.int32(TYPES.index(k)),area=np.int32(aim.sum()))
            records.append(sample)
    out={k:np.stack([x[k]for x in records])for k in records[0]}if records else dict(classes=np.empty(0,'i'))
    return key,save82(path,out),out['classes'].tolist()
def generate86(n=3):
    init82();thread85()
    json84(STRESS/'settings.json',dict(plan=CFG86,src=src('more85','phone85','augment86','alternatives39','bench84'),scope=filehash(M/'rehearsal/protocol.json')))
    tic=time.time()
    with ProcessPoolExecutor(n,initializer=init82)as pool:
        for z in ['dev','train']:
            keys=[k for k in stages84()if zone84(k)==z]
            agg=Counter();items={}
            for k,digest,labels in pool.map(stressitem,keys):
                items[k]=digest;agg.update(TYPES[i]for i in labels)
                if len(items)%8==0:print(z,len(items),dict(agg),int(time.time()-tic),'s',flush=True)
            json84(STRESS/z/'index.json',dict(code=filehash(STRESS/'settings.json'),entries=items,stats=dict(agg)))
            print('completed camera',z,dict(agg),flush=True)
def handheld86(z):
    assert z in ('train','dev')
    for key,h in rd(STRESS/z/'index.json')['entries'].items():
        loaded=load30(STRESS/z/(key+'.npz'),h)
        for i,label in enumerate(loaded['classes']):yield key,{k:d[i]for k,d in loaded.items()},int(label)
if __name__=='__main__':generate86()
