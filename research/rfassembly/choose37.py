"""Select recognition of *visible* construction only with control data from another booklet."""
from neighbors37 import *
PLANS37=('refined','merit','full','same_camera','linked','two_cameras')
CHOICE37=dict(proposals=PLANS37,score='Rank by complete 10696 clean top one then top three, then minimum top one across the six camera groups. Exact ties prefer earlier simpler variant. No tuning on 31146 labels.',screen='Evidence margin greater than the largest control error when offering a first suggestion. Never auto-approve a stage based on visual similarity.',manual=['control','build'])
def ordered37(primary,proposals,diff):
    # All candidates carry the same camera-independent prior. Only directly evaluated or linked poses can win.
    values=primary['rank'][:,:,0].copy()
    rows=primary['choice'];n,m=diff['changed'].shape[0],diff['changed'].shape[2]
    picked=proposals['picked']
    at=np.arange(n)[:,None];col=np.arange(n)
    prior=np.full((n,m),-np.inf,'d');prior[at,rows]=values
    best=values.max(1)
    coarse=np.maximum(prior,best[:,None]-.24)-best[:,None]
    fitted=diff['quality'].astype('d')
    def filled(s):
        a=np.maximum(prior,-2.)-5.
        a[at,picked]=s
        return a
    order=np.argsort(-fitted,axis=1,kind='stable')
    ready=diff['ready']
    amount,photo,shape,gain,strength,delta=diff['changed'].transpose(3,0,1,2)
    loss=.12*strength*(.52*photo+.84*shape+.32*gain)
    available=np.where(ready,fitted[:,:,None]+delta,-np.inf)
    best_fit=np.maximum(filled(fitted),available.max(1))
    def within(plain,weight,local):
        return np.maximum(filled(fitted),(available+weight*local).max(1))+plain*coarse
    full=filled(fitted)
    joint=within(.12,1.,loss)
    # Ask whether both plausible cameras support the same change.
    i,j=order[:,0],order[:,1]
    q=joint.copy()
    both=ready[col,i]&ready[col,j]
    for ix in range(n):
        a,b=i[ix],j[ix]
        if both[ix,picked[ix,a]]and both[ix,picked[ix,b]]:
            shared=both[ix]
            u=(loss+delta)[ix,a];v=(loss+delta)[ix,b]
            w=np.exp(-10.*(fitted[ix,a]-fitted[ix,b]))
            d=(u+w*(v-v[picked[ix,a]]))/(1.+w)
            q[ix,shared]=fitted[ix,a]+d[shared]+.12*coarse[ix,shared]
    return dict(refined=prior,merit=filled(proposals['merit']),full=full,
               same_camera=best_fit+.12*coarse,linked=joint,two_cameras=q)
def matcher37(z):
    assert read09(MOTION37)==option37()
    res=ordered37(readrank37(z),fitted37(z),readchanges37(z))
    assert tuple(res)==PLANS37
    return res
def sort37(scores):
    order=preferred36(scores,min(9,scores.shape[1]))
    sorted_val=np.take_along_axis(scores,order,axis=1)
    assert np.isfinite(sorted_val[:,:3]).all()
    margin=sorted_val[:,0]-sorted_val[:,1]
    return order,margin
def assess37(z,scores,cut=None):
    seq=book37(z)
    truth=bank37(z,True);n=np.int32([i for i,(row,_)in enumerate(truth)if not row['changed']])
    gold=np.int32([seq.index(truth[i][0]['stage'])for i in n])
    group=np.int32([truth[i][0]['photo']for i in n])
    order,gap=sort37(scores)
    order=order[n];gap=gap[n]
    assert len(gold)==len(seq)*POSITIONS37[z]
    rank=np.where(order==gold[:,None],np.arange(order.shape[1])+1,1000).min(1)
    if cut is None:
        assert z=='control'
        cut=float(np.max(gap[rank!=1],initial=.003))
    offer=gap>cut
    return dict(n=len(n),first=int((rank<=1).sum()),three=int((rank<=3).sum()),nine=int((rank<=9).sum()),
            gap=cut,offered=int(offer.sum()),incorrect=int((offer&(rank!=1)).sum()),
            camera=[int(((group==j)&(rank==1)).sum())for j in range(POSITIONS37[z])])
def plan37():
    return dict(settings=CHOICE37,source=codes24('choose37 neighbors37 reader37 focus37 books37 sequence37'),search=sha09(MOTION37),trial=sha09(DIFF37/'control.json'))
def choose37(freeze=False):
    results={k:assess37('control',v)for k,v in matcher37('control').items()}
    selected=max(results,key=lambda k:(results[k]['first'],results[k]['three'],min(results[k]['camera'])))
    for m,v in results.items():print(m,v,flush=True)
    print('winner',selected,flush=True)
    if freeze:frozen_file(LOCK37,dict(algorithm=plan37(),selected=selected,results=results,approval=False))
def readchoice37():
    f=read09(LOCK37);assert f['algorithm']==plan37()
    name=f['selected']
    return name,f['results'][name]['gap']
if __name__=='__main__':
    for k in sys.argv[1:]:
        assert k in ('trial','freeze')
        choose37(k=='freeze')
