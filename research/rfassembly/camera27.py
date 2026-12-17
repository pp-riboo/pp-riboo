"""RGB-only, multi-scale part reader. The reference may contain a vocabulary, never a query label or pose."""
from advance26 import *
S27=P/'v27'
FRAMING27=dict(floor=.20,display=.35,control=.45,max_parts=48,raw=True,masked=True,reflections=False,turns=4,
      overlap='same box suppression as v21, with 7 views as in v25. Masks mapped by target pixel centers.',
      conditioning='Every query comes from a predicted region. No input foreground, frame position, step, truth count, pose, filename or observed colors from the answer.')
def slices27(box):
    l,t,r,b=np.r_[np.floor(box[:2]),np.ceil(box[2:4])].astype('i')
    return slice(t,b),slice(l,r)
def unwarp27(m,box,mapping):
    # Reconstruct the mask in its predicted integer enclosure only. Pixels use the same letterbox as the RF detector.
    (xl,yl,xr,yr),off,scale=mapping
    v,u=slices27(box)
    assert xl<=u.start<u.stop<=xr and yl<=v.start<v.stop<=yr
    x=np.floor((np.arange(u.start,u.stop)+.5-xl)*scale[0]+off[0]).astype('i')
    y=np.floor((np.arange(v.start,v.stop)+.5-yl)*scale[1]+off[1]).astype('i')
    return np.ascontiguousarray(m[np.ix_(y.clip(0,m.shape[0]-1),x.clip(0,m.shape[1]-1))],dtype=bool)
def find27(raw,pred,poses):
    # deproject21 preserves per-tile generation order. Duplicate rounded scores must never switch masks.
    cache=[]
    for (scores,arr),((left,top,right,bottom),off,scale) in zip(pred,poses,strict=True):
        src=arr.to('cpu').numpy()
        lim=np.float32([right-left,bottom-top]*2)
        index={}
        for i,(s,m) in enumerate(zip(scores,src,strict=True)):
            x,y,w,h=cv2.boundingRect(m.astype('u1'))
            a=((np.float32([x,y,x+w,y+h])-off)/scale).clip(0,lim)+np.float32([left,top]*2)
            if w*h>=12 and m.sum()>=12:
                index.setdefault(tuple(a)+(s,),i)
        cache.append((src,index))
    result=[]
    for item in raw:
        src,ids=cache[int(item[5])]
        m=src[ids[tuple(item[:5])]]
        result.append(unwarp27(m,item,poses[int(item[5])]))
    return result
def sub27(rgb,boxes,masks):
    if not len(boxes):return np.empty([0,2,96,96],'u1')
    out=np.empty([len(boxes),2,96,96],'u1')
    for i,(b,m)in enumerate(zip(boxes,masks,strict=True)):
        crop=rgb[slices27(b)];h,w=m.shape
        assert crop.shape==(h,w,3)
        out[i]=crop26(crop,m,(0,0,w,h))
    return out
def unpack27(rgb,picks,maps,mode='center',cut=.35,count=48):
    p=deproject21(picks,maps,(rgb.shape[1],rgb.shape[0]))
    b=cap25(p,cut,mode,count)
    masks=find27(b,picks,maps)
    return NS(boxes=b,masks=masks,crops=sub27(rgb,b,masks))
@torch.inference_mode()
def detect27(net,images,which=('center',),cut=.35,count=48):
    assert cut>=FRAMING27['floor']and len(images)>0
    v=[image_views25(im,True)for im in images]
    pred=iter(rf21.predictions(net,[g for frames,maps in v for g in frames],FRAMING27['floor']))
    out=[]
    for (frames,maps),rgb in zip(v,images,strict=True):
        picks=[next(pred)for _ in frames]
        out.append({mode:unpack27(rgb,picks,maps,mode,cut,count)for mode in which})
    return out
def cut27(entry,cut=.35):
    k=int(np.count_nonzero(entry.boxes[:,4]>=cut))
    assert np.all(np.diff(entry.boxes[:,4])<=0)
    return NS(boxes=entry.boxes[:k],masks=entry.masks[:k],crops=entry.crops[:k])
def flatten27(a):
    lengths=np.int32([len(z.boxes)for z in a])
    start=np.r_[0,np.cumsum(lengths)]
    crops=np.concatenate([z.crops for z in a])
    return crops,[slice(i,j)for i,j in zip(start[:-1],start[1:],strict=True)]
def model27(v):
    if v=='v21':w,h=shared21()
    elif v=='v25':w,h=load25()
    else:w,h=reload26(v)
    w.net.eval();h.eval()
    return w,h
def describe27(v):
    if v=='v21':
        q=record21()['chosen'];orig=base26()['development']
    elif v=='v25':
        q=learned25()['choice'];orig=base26()['development']
    else:
        q=history26(v)['choice'];orig=q['development']
    return dict(name=v,checkpoint=q['sha'],score=orig['rule'])
def gallery27(w,h,keys):
    assert len(keys)==len(set(keys))
    additions=[k for k in keys if k not in books26()['development']]
    if not additions:return bank26(w,h,keys)
    # For an unseen design, build fixed views strictly from the prospective CAD. No photographs or labels.
    dst=defaultdict(list)
    for j in range(0,len(keys),16):
        a=np.concatenate([render_bank26(k)if k in additions else lookup26(k)for k in keys[j:j+16]])
        for f,v in encode20(w,h,a,1,96).items():
            if f=='cls':continue
            dst[f].append(v.reshape(-1,NREF20,v.shape[-1]))
    return {k:torch.cat(v)for k,v in dst.items()}
def features27(w,h,crops,mode='raw'):
    assert len(crops)and mode in ('raw','mask')
    return look26(w,h,crops[:,0]if mode=='raw'else crops,turns=FRAMING27['turns'])
def scores27(gallery,features,keys,prior):
    # Negative evidence from never seen labels must not suppress CAD-only designs.
    result=logits20(gallery,features)
    ids={k:i for i,k in enumerate(prior)}
    z=features['cls'].mean(1)
    assert z.size(1)==len(ids)and len(keys)==result['value'].shape[1]
    class_prior=scales20(z)
    index=[ids.get(k,-1)for k in keys]
    evidence=class_prior[:,index].clone().clip(-4.,5.)
    evidence[:,torch.tensor(index)<0]=0.
    result['training']=evidence
    return result
def n_codes27(h):
    trained=list26('train')
    n=len(h.codebook)
    assert n in (256,694)
    return trained[:n]
def confirm27():
    # A deliberately tied score, near a tile seam and with a duplicate. Confirm that masks are not exchanged.
    rng=np.random.default_rng(28)
    for h,w in [(576,768),(768,576),(384,384),(137,781),(1089,683)]:
        rgb=rng.integers(0,256,(h,w,3),dtype='u1');views,maps=image_views25(rgb)
        preds=[]
        for _ in views:
            m=np.zeros((4,384,384),bool)
            m[0,80:133,119:231]=True;m[0,80:104,119:145]=False
            m[1,194:230,63:97]=True;m[2,215:223,143:209]=True;m[3]=m[0]
            preds.append((np.float32([.45,.45,.35,.45]),torch.from_numpy(m)))
        for mode in ('whole','base','center'):
            s=unpack27(rgb,preds,maps,mode)
            boxes=cap25(deproject21(preds,maps,(w,h)),.35,mode)
            assert np.array_equal(s.boxes,boxes)and len(s.masks)==len(boxes)and all(a.any()for a in s.masks)
            assert np.array_equal(cut27(s,.45).boxes,boxes[boxes[:,4]>=.45])
            assert s.crops.shape==(len(boxes),2,96,96)
            for b,m in zip(boxes,s.masks,strict=True):
                if b[5]==0 and abs(b[4]-.45)<.00001 and (b[2]-b[0])>(b[3]-b[1])*1.5:
                    assert .71<m.mean()<.97
    print('mask reprojection and crop checks passed')
if __name__=='__main__':confirm27()
