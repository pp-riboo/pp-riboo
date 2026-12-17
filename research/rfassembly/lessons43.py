"""Two controlled continuations of 26 joint. Camera, exposure order, hard shapes and replay are identical."""
from advance26 import *
from harvest43 import codes43,atlas43,saved43,root43,FIN43,RULE43,S43,SEED43
from concurrent.futures import ThreadPoolExecutor
from sampling25 import take25,target25,photo25
from collections import deque
import hashlib
ARMS43=('repeat','rank')
STAGES43=2
PREFER43=dict(seed=SEED43,epochs=STAGES43,new_primary=15,mobile=6,old_cad=6,extra_rare=3,extra_partial=2,
     loose=16,rf_batch=4,rf_period=3,rate=dict(identity=.00020,dino=.0000017,projection=.000016,segment=.000015),
     selection='Both arms start at joint 26, including the last three DINOv2 blocks, projections, RF object and mask heads, identity and dimension regressors. No unrelated vision model. Extend the identity training codebook using only actually seen training instances. Final CAD retrieval uses an identical fixed list in all comparisons.',
     supervision='At least one pass per epoch over new train fragments, six equal slots of mobile and six old CAD each batch. Additional inverse-frequency and partial exposure sampling. One loose-example permutation for both epochs, wrap after exhaustion. Replay all 6180 RF images plus one view per clean 39 training frame in one permutation. Every prediction uses a single query.',
     change='Same initial weights and teaching order. Repeat = v26 loss. Rank = extra hard boundaries between distinct part IDs, especially partially visible shapes. Increase the penalty for a nearly indistinguishable but wrong shape in the current batch and in the codebook. Do not treat two instances of the same design as negatives.')
CACHE43=S43/'streams'
LIST43=CACHE43/'all-exposures.json'
def constraints43():
    return dict(cfg=PREFER43,entries=sha09(FIN43),choices=sha09(CHOSEN26),arms=list(ARMS43),
            program=codes24('lessons43 harvest43 advance26 mix26 sampling25 paired26 fit25 catalog26'))
def packstreams43():
    # Store each pristine simulated mask with its paired clean pixels. Replaying the learner needs no answer files.
    atlas=atlas43();n=atlas['counts']['images']
    assert n==2575 and len(codes43())==len(set(codes43()))
    ledger={};counter=0;time0=perf_counter()
    path=CACHE43/'renders'
    path.mkdir(exist_ok=True,parents=True)
    for i,h in atlas['registry'].items():
        index=int(i)
        assert h==sha09(root43(index).with_suffix('.json'))
        labels,stream=saved43(index)
        for im,mat in zip(stream['photos'],stream['instances'],strict=True):
            name='%04d.npy'%counter
            out=path/name;pair=np.dstack((im,mat))
            assert len(np.unique(mat))>1 and pair.shape==(384,384,4)
            if not out.exists():
                with out.open('xb')as dst:np.save(dst,pair,allow_pickle=False)
            assert np.array_equal(np.load(out,allow_pickle=False),pair)
            ledger[name]=sha09(out);counter+=1
        if index%100==99:print('packed RF masks',counter,n,round(perf_counter()-time0,1),'s',flush=True)
    assert n==len(ledger)
    frozen_file(LIST43,dict(rules=constraints43(),frames=ledger))
    print('image/mask entries',counter,'training identities',len(codes43()),flush=True)
def trainshapes43():
    codes=codes43()
    raw=[]
    for k in codes:
        v,_=model26(k)
        dims=np.sort(np.ptp(v.astype('d'),axis=0)).clip(.025)
        raw.append([np.log(dims[0]/dims[2]),np.log(dims[1]/dims[2]),np.log(dims[2])])
    x=np.float32(raw)
    return torch.as_tensor((x-x[:256].mean(0))/x[:256].std(0).clip(.01),device='cuda')
def extended43():
    codes=codes43();look={k:i for i,k in enumerate(codes)}
    data=training26()
    # Keep the full replay bank on the CPU. Do not discard examples just to stay under VRAM limits.
    data.replay=data.replay.cpu();data.yold=data.yold.cpu()
    assert list26('train')==codes[:694]
    data.prior=len(data.labels)
    atlas=atlas43();nr=atlas['counts']['instances']
    pix=torch.empty((nr,3,96,96),dtype=torch.uint8,device='cuda')
    rows=[];offset=0
    for j,h in atlas['registry'].items():
        assert h==sha09(root43(int(j)).with_suffix('.json'))
        block,m=saved43(int(j))
        pix[offset:offset+len(block)].copy_(torch.from_numpy(m['triplets']))
        rows.extend(block);offset+=len(block)
    assert offset==nr
    labels=torch.tensor([look[q['symbol']]for q in rows],device='cuda')
    fraction=np.float32([q['observed_fraction']for q in rows])
    w=torch.tensor(np.minimum(1.,.5+fraction),device='cuda')
    data.anchor=torch.cat([data.anchor,pix]);del pix
    data.labels=torch.cat([data.labels,labels])
    data.confidence=torch.cat([data.confidence,w])
    data.low=np.where(fraction<.4)[0]+data.prior
    data.depth=trainshapes43()
    assert len(torch.unique(torch.cat([data.yold,data.labels.cpu()])))==len(codes)
    assert torch.allclose(data.depth[:694],shape26(),atol=1e-5)
    return data
def perm43(ids,total,rng):
    return np.concatenate([rng.permutation(ids)for _ in range(math.ceil(total/len(ids)))])[:total]
def plan43(d):
    y=d.labels.cpu().numpy();count=len(y);sets=[];ledgers=[]
    groups=math.ceil((count-d.prior)/15)
    rng=np.random.default_rng(SEED43+128)
    old=perm43(np.arange(len(d.replay)),groups*16*STAGES43,rng).reshape(STAGES43,groups,16)
    assert len(np.unique(old))==len(d.replay)
    # Draw across epoch boundaries, so that even the larger old CAD group is seen in full.
    mobile_all=perm43(np.arange(d.real),groups*6*STAGES43,rng).reshape(STAGES43,groups,6)
    cad_all=perm43(np.arange(d.real,d.prior),groups*6*STAGES43,rng).reshape(STAGES43,groups,6)
    assert len(np.unique(cad_all))==d.prior-d.real and len(np.unique(mobile_all))==d.real
    for epoch in range(STAGES43):
        fresh=perm43(np.arange(d.prior,count),groups*15,rng).reshape(groups,15)
        mobile=mobile_all[epoch]
        cad=cad_all[epoch]
        pw=1./np.bincount(y)[y].astype(float)**.8
        rare=rng.choice(count,(groups,3),p=pw/pw.sum())
        clipped=rng.choice(d.low,(groups,2))
        v=np.concatenate([fresh,mobile,cad,rare,clipped],axis=1)
        assert v.shape==(groups,32)and len(np.unique(fresh))==count-d.prior
        order=hashlib.sha256(v.astype('<i4').tobytes()+old[epoch].astype('<i4').tobytes()).hexdigest()
        ledgers.append(dict(epoch=epoch+1,batches=groups,images=int(v.size),mobile=int((v<d.real).sum()),
                new=int((v>=d.prior).sum()),distinct=int(len(np.unique(v))),loose=int(old[epoch].size),order=order))
        sets.append((torch.from_numpy(v).cuda(),torch.from_numpy(old[epoch])))
    assert len(np.unique(np.concatenate([v[0].cpu().numpy()for v in sets])))==count
    return sets,ledgers
def updates43():
    index=read09(LIST43);assert index['rules']==constraints43()
    data=samples25()
    rng=np.random.default_rng(SEED43+889)
    reuse=index25(*data,SEED43+56)
    extra=[('new',i,0,int(rng.integers(1<<30)))for i in range(len(index['frames']))]
    todo=reuse+extra;rng.shuffle(todo)
    assert len(todo)==8755
    return data,todo,index['frames']
def load_new43(row,reference):
    kind,i,_,seed=row;rng=np.random.default_rng(seed)
    name='%04d.npy'%i;f=CACHE43/'renders'/name
    assert kind=='new'and sha09(f)==reference[name]
    b=np.load(f,allow_pickle=False);assert b.shape==(384,384,4)
    if rng.random()<.5:b=b[:,::-1]
    if rng.random()<.5:b=np.rot90(b,int(rng.integers(1,4)))
    m=b[:,:,3];keys=np.unique(m);keys=keys[keys>0]
    image=photo25(b[:,:,:3],rng,True)
    q=target25(image,m,keys,m>0,limit=20)
    if q is None:q=target25(image,m,keys,m>0,limit=8)
    assert q is not None and len(q['numbers'])<=100
    return q
def cycle43(data,seq,reference):
    def load(j):return [take25(data,q)if q[0]!='new'else load_new43(q,reference)for q in seq[j:j+4]]
    with ThreadPoolExecutor(2)as pool:
        queued=deque()
        for j in range(0,len(seq),4):
            queued.append(pool.submit(load,j))
            if len(queued)>=4:yield queued.popleft().result()
        while queued:yield queued.popleft().result()
def moments43(d,seq,replay):
    pairs=paired_pixels26(d.anchor[seq])
    x=d.replay[replay].cuda()[:,None].float()/255.
    old=train_aug20(x)
    full=normalize26(torch.cat([pairs,old]))
    label=torch.cat([d.labels[seq],d.labels[seq],d.yold[replay].cuda()])
    weights=torch.cat([d.confidence[seq],torch.ones(len(seq)+len(replay),device='cuda')])
    return full,label,weights
if __name__=='__main__':packstreams43()
