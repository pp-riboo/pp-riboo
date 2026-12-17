"""Small independent augmentation bank. Disjoint RNG and file set from the retrieval gallery."""
from harvest26 import *
LOOSE26=S26/'auxiliary'
EXTRA26=LOOSE26/'list.json'
EACH26=12
def add26():
    items=list26('train')[256:]
    digest={};combined=hashlib.sha256()
    for i,k in enumerate(items):
        key=int(hashlib.sha256((str(SEED26)+':learn-only:'+k).encode()).hexdigest()[:13],16)
        rng=np.random.default_rng(key)
        path=LOOSE26/('learn-'+k+'.npy')
        if not path.is_file():
            path.parent.mkdir(exist_ok=True,parents=True)
            src=prep20(k)
            views=np.stack([show20(src,rng,j,True)[0]for j in range(EACH26)])
            with path.open('xb')as f:np.save(f,views,allow_pickle=False)
        data=np.load(path,allow_pickle=False)
        assert data.shape==(EACH26,192,192)and data.dtype=='u1'
        digest[k]=sha09(path)
        h={hashlib.sha256(x.tobytes()).hexdigest()for x in data}
        ref={hashlib.sha256(x.tobytes()).hexdigest()for x in lookup26(k)}
        assert len(h)==EACH26 and len(ref)==NREF20 and h.isdisjoint(ref)
        combined.update(data.tobytes())
        if i%96==95:print('training reference views',i+1,(i+1)*EACH26,flush=True)
    frozen_file(EXTRA26,dict(code=sha09(A/'library26.py'),catalog=sha09(INDEX26),gallery=sha09(SIGN26),
        files=digest,each=EACH26,images=EACH26*len(items),total=combined.hexdigest()))
    print('extra single-piece views',len(items),EACH26*len(items))
def more26():
    spec=read09(EXTRA26)
    assert spec['code']==sha09(A/'library26.py')and spec['catalog']==sha09(INDEX26)
    parts=[];ids=[]
    for i,k in enumerate(list26('train')[256:],256):
        p=LOOSE26/('learn-'+k+'.npy')
        assert sha09(p)==spec['files'][k]
        parts.append(np.load(p,allow_pickle=False));ids.extend([i]*EACH26)
    batch=np.concatenate(parts)
    assert hashlib.sha256(batch.tobytes()).hexdigest()==spec['total']
    return batch,np.int64(ids)
if __name__=='__main__':
    cv2.setNumThreads(1);add26()
