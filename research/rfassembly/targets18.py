"""Training/development supervision from calibrated photos and generated scenes, never test cases."""
from candidates18 import *
def angles18(y,p):
    a=p['pose']
    mat=matrix15(a[:,:,:3].reshape(-1,3).astype('d')).reshape(*a.shape[:2],3,3)
    angle=np.degrees(np.arccos(np.clip(.5*((mat*y['orientation'][:,None]).sum((2,3))-1.),-1.,1.)))
    obs=p['mask']>=128;true=y['truth'][:,None]>=128
    m=(obs&true).sum((2,3))/(obs|true).sum((2,3)).clip(min=1.)
    supported=(angle<15.)&(m>=.75)
    value=.32*np.exp(-(angle/22.)**1.2)+.28*m+.15*(angle<15)+.25*supported
    return dict(angle=angle.astype('f'),iou=m.astype('f'),yes=supported.astype('f'),value=value.astype('f'),tag=y['tags'],color=y['color'],edited=y['modified'])
def sections18(targets):
    t=targets['tag'];cad=np.char.startswith(t,'cad-')
    return dict(photo=t=='photo',phone_cover=(~cad)&(t!='photo'),paint=cad&targets['color'],neutral=cad&~targets['color'],changed=targets['edited'],
        synthetic_plain=(t=='cad-plain'),overall=t!='')
def report18(q,indices):
    select=(np.arange(len(indices)),indices)
    v={}
    for key,w in sections18(q).items():
        ok=q['yes'][select][w]>0
        a=q['angle'][select][w]
        i=q['iou'][select][w]
        fit=q['value'][select][w]
        v[key]=dict(n=len(a),selected=int(ok.sum()),fraction=float(ok.mean()),score=float(fit.mean()),angle=float(np.median(a)),iou=float(i.mean()),
            silhouette=int((i>=.75).sum()),within15=int((a<15).sum()),flip=int(((i>.75)&(a>85)).sum()))
    utility=sum(w*(v[k]['fraction']*.7+v[k]['score']*.3)for k,w in [('photo',.31),('phone_cover',.26),('paint',.25),('neutral',.18)])
    return dict(metrics=v,utility=utility)
def joined18(v):
    return {k:np.concatenate([e[k]for e in v])for k in v[0]}
def benchmark18(q,fit):
    oracle=q['value'].argmax(1)
    assert np.array_equal(q['yes'][np.arange(len(oracle)),oracle],q['yes'].max(1))
    refs={k:np.full(len(fit),2*i,'i')for i,k in enumerate(ROUTES18)}
    refs.update(fit=fit.argmax(1),oracle=oracle)
    return {k:report18(q,v)for k,v in refs.items()}
def progress18():
    assert not LOCK18.exists()
    ls=[];fit=[];ratios=[]
    for i in range(len(entities15('dev'))):
        p=content18('dev',i);y=learn18('dev',i)
        assert np.array_equal(p['rgb'],y['rgb'])
        ls.append(angles18(y,p));fit.append(p['fit'])
        a=(p['mask'].reshape(-1,96,96)>127).astype('f')
        b=p['surface'][:,:,0].reshape(-1,80,80)>127
        a=np.stack([cv2.resize(v,(80,80),interpolation=cv2.INTER_AREA)>.5 for v in a])
        ratios.extend(((a&b).sum((1,2))/(a|b).sum((1,2)).clip(min=1)).tolist())
    hd=joined18(ls);q=benchmark18(hd,np.concatenate(fit))
    for key,v in q.items():
        print(key,round(v['utility'],4),[(k,x['selected'],x['n'],x['flip'])for k,x in v['metrics'].items()if k not in ('overall','synthetic_plain')])
    med=np.quantile(ratios,[0,.01,.25,.5,.75,1]).tolist()
    print('correspondence',med)
    frozen_file(S18/'ceilings.json',dict(inputs=sha09(TEACH18/'dev.json'),code=sha09(A/'targets18.py'),dev=q,mask_iou=med,
       info='Oracle is the best candidate according to training labels for diagnosis only. Never used at prediction. Virtual camera coordinate scores on development, not external validation.'))
if __name__=='__main__':progress18()
