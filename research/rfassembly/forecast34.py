"""Forecast status per reference part under competing pose hypotheses. No image labels or ground-truth poses used."""
from stable33 import deterministic33
from views34 import *
from fit33 import load33,COMPLETE33,FINAL33,SCHEME33,READ33,candidates33,readout33,live33,to_gpu28
SCORES34=S34/'estimates'
SHEET34=SCORES34/'method.json'
SELECT34=S34/'choice.json'
HOLD34=S34/'locked.json'
TAGS34=['foreground','first','consensus','robust']
RULES34=dict(methods=TAGS34,bias=.10,keep=3,verified=False,
       outline='Foreground discontinuity control uses absence of a visible surface attenuated by estimated cover. Learned methods all use the same comparator weights and 3D nominal. First uses top pose. Consensus combines up to three pose scores per slot with softmax. Robust also discounts weak alignment. Only mark a pixel on the first projected instance for comparison.',
       camera='The camera sees neither targets nor filenames. Only the expected model is supplied. Pixel position output at 384x384. Ties use the stable slot and pixel order.',
       study='Hyperparameters, signal choice and cuts locked using OMR development predictions only. No predicted result is an installation approval.')
def pipeline34():
    assert read09(FINAL33)['state']==sha09(COMPLETE33)and read09(RENDER34)==config34()
    assert read09(FINAL33)['rule']['replays']==codes24('replay33 stable33 rescore33')
    return dict(rule=RULES34,forms=READ33,camera=sha09(RENDER34),model=sha09(FINAL33),
          code=codes24('forecast34 views34 evidence33 compare33 fit33 pose32 draw32 geometry29 maps33'))
def channels34(images,candidates,style,model,head):
    b=len(images);k=candidates.shape[1]
    assert 1<=b<=12 and k==3 and images.shape[1:]==(384,384,3)
    x=to_gpu28(images)/255.
    observed,tokens=live33(model,x)
    yes=torch.full((b,1,1,1),float(style=='color'),device='cuda')
    scores=[]
    for i in range(k):
        raw=to_gpu28(candidates[:,i])
        if i==0:
            empty=(1.-observed[:,0:1]).clip(0.,1.)*(1.-observed[:,2:3]).clip(0.,1.)
            proxies=torch.cat([1.-empty,empty,observed[:,2:3]],1)
            baseline=candidates33(proxies,raw)
        out=readout33(head,x,raw,yes,observed,tokens)
        p=out.softmax(1)
        scores.append(candidates33(p,raw))
    def array(t):return t.detach().cpu().numpy()
    collect={name:array(torch.stack([x[name]for x in scores],1))for name in scores[0]}
    collect.update({'default_'+key:array(t)for key,t in baseline.items()})
    return collect
def confidence34(q):
    # Score conditional agreement with the query. No assumption that this calibrated the target domain.
    a=q['signals'][:,0]
    rotation=q['rot'][:,0:1]
    d=np.sum(rotation*q['rot'],axis=(2,3))
    tie=d<1.+2.*np.cos(np.deg2rad(29.))
    utility=q['quality']
    margin=utility[:,0]-np.where(tie,utility,-10.).max(1)
    return (.55*a[:,1]+.20*np.clip((a[:,2]+.16)/.43,0.,1.)+.16*np.clip(a[:,3]/.55,0.,1.)
        +.09*np.clip(margin/.13,0.,1.)).clip(.0,1.)
def digest34(q,raw):
    qscore=q['quality']
    weight=np.exp((qscore-qscore[:,:1])/RULES34['bias'])
    weight/=weight.sum(1,keepdims=True)
    accept=confidence34(q)
    values=raw['confidence']
    allowed=raw['pixels'][:,0]>=READ33['min_area']
    avg=np.sum(values*weight[:,:,None],axis=1)
    merged=.45*values[:,0]+.55*avg
    # All reported coordinates must belong to the best reference pose. Alternatives modulate probability only.
    scores=dict(foreground=raw['default_confidence'],first=values[:,0],consensus=merged,
                robust=merged*(.53+.47*np.clip((accept[:,None]-.42)/.45,0.,1.)))
    items={}
    for name in TAGS34:
        score=np.where(allowed,scores[name],-1.)
        order=np.argsort(-score,axis=1,kind='stable')[:,:2]
        idx=np.arange(len(order))[:,None]
        ok=allowed[idx,order]
        keys=order*ok
        trace=dict(number=keys,confidence=np.where(ok,score[idx,order],-1.))
        for k in ['pixels','x','y','mean','obstructed','peak']:
            src=raw['default_'+k]if name=='foreground'else raw[k][:,0]
            a=src[idx,keys]
            trace[k]=np.where(ok,2*a+1 if k in ('x','y')else a,0)
        # Check surface ownership and a stable order for the first two proposed markings.
        trace['available']=ok[:,0]
        trace['pose']=accept
        trace['score_vector']=score
        assert np.all(trace['confidence'][:,0]>=trace['confidence'][:,1])
        items.update({name+'__'+k:v for k,v in trace.items()})
    return items
@torch.inference_mode()
def predict34(g,imgs,q,style,model,head):
    assert len(q['features'])==len(imgs)
    parts=[]
    for i in range(0,len(imgs),8):
        parts.append(channels34(imgs[i:i+8],q['features'][i:i+8],style,model,head))
    pred={k:np.concatenate([r[k]for r in parts])for k in parts[0]}
    table=digest34(q,pred)
    for k in TAGS34:
        x=table[k+'__x'];y=table[k+'__y']
        sites=table[k+'__number']
        val=q['features'][np.arange(len(x))[:,None],0,y//2,x//2,8]
        assert ((val==sites)|(sites==0)).all()
        assert not (sites>g.count).any()
    # Keep a compact record to analyze which candidate was absent or wrongly ranked after sealing.
    return dict(**table,quality=q['quality'],rot=q['rot'][:,0],t=q['t'][:,0],lens=q['focal'][:,0],
        area=pred['pixels'][:,0],obstruction=pred['obstructed'][:,0],observed_risk=pred['mean'][:,0],
        maximum=pred['peak'][:,0],x=pred['x'][:,0]*2+1,y=pred['y'][:,0]*2+1)
def sourcecase34(z,i):
    return assembly32(reserve25()[z][i])if z in ('dev','next')else geom32(i)
def run34(z):
    if z!='dev':
        from policy34 import confirm34
        confirm34()
    deterministic33();seed25(SEED29)
    frozen_file(SHEET34,pipeline34())
    model,head=load33()
    digest=sha09(VIEWS34/(z+'.json'))
    tick=perf_counter()
    refs={}
    for j,i in enumerate(lesson34(z)):
        g=sourcecase34(z,i)
        entries={}
        for mode in kinds34(z,i):
            p=SCORES34/z/(str(i)+'-'+mode+'.npz')
            info=p.with_suffix('.json')
            if not info.exists():
                im,q=pull34(z,i,mode)
                raw=predict34(g,im,q,mode,model,head)
                signature=save30(p,raw,S34)
                frozen_file(info,dict(views=digest,method=sha09(SHEET34),hash=signature,n=len(im)))
            note=read09(info)
            assert note['method']==sha09(SHEET34)and note['views']==digest and sha09(p)==note['hash']
            entries[mode]=sha09(info)
        refs[str(i)]=entries
        if j==0 or (j+1)%10==0:print('predicted',z,j+1,len(lesson34(z)),int(perf_counter()-tick),'s',flush=True)
    frozen_file(SCORES34/(z+'.json'),dict(setup=sha09(SHEET34),predictions=refs))
    print('saved',z,len(refs),flush=True)
def load_estimate34(z,i,style):
    record=read09(SCORES34/(z+'.json'))
    f=SCORES34/z/(str(i)+'-'+style+'.npz');q=f.with_suffix('.json')
    assert record['setup']==sha09(SHEET34)and record['predictions'][str(i)][style]==sha09(q)
    return load30(f,read09(q)['hash'])
def branch34(values,key):
    return {k.split('__',1)[1]:v for k,v in values.items()if k.startswith(key+'__')}
if __name__=='__main__':
    for z in sys.argv[1:]:run34(z)
