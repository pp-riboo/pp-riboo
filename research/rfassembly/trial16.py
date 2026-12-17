"""Frozen single-frame pose, multi-object and transfer tests. Test labels are absent during inference."""
from ocpose16 import *
from mixed15 import *
RESP16=S16/'forecasts'
SCORE16=S16/'phone-results.json'
PHY16=S16/'mixed-results.json'
COND16=['photo','stripe','fork']
def choice16():
    selected=read09(DEVCAM16);a=select16()
    assert selected['source']==sha09(DEVRESP16)
    assert selected['cases']==[sha09(pose_file16(i))for i in range(10)]
    options=selected['summary'];winner=selected['winner']
    assert winner==max(options,key=lambda k:rankpose16(options[k]['sections']))
    assert winner=='image-bridge'
    target=max(VAR16,key=lambda k:picked16(k)['selected']['dev']['switch']['both'])
    other=max([k for k in ROUTES16 if k.startswith(target+'-')],key=lambda k:options[k]['utility'])
    assert other=='target-bridge'
    return dict(source=sha09(PICK16),recipe=a['recipe'],developer=sha09(DEVCAM16),primary=winner,dual=target,supplemental=other,
          methods=[*CONTROL16,winner,other],conditions=COND16,code={k:sha09(A/k)for k in ['trial16.py','grade16.py','recheck16.py','protocol16.json']},
          record=sha09(LOCK15),previous=sha09(PRED15),previous_metrics=sha09(PHYS15),
          lens=locked15()['ranges'],transfer=locked15()['transfer']['mode'],
          policy='Fixed before any new evaluation downloads. Older limited camera and same broad lens. One object uses the highest developer score. When targets compete use target selection decided by developer switch pairs. Two-target photo montages and derivatives are not new photos. No trained completion is evidence of material. No approval or changes to cutoffs.')
@lru_cache(1)
def fixed16():
    cfg=read09(LOCK16)
    assert cfg==choice16()
    return cfg
def file16(tag):
    assert re.fullmatch('[a-zA-Z0-9_-]+',tag)
    return RESP16/(tag+'.npz')
def ok16(tag):
    p=file16(tag);r=p.with_suffix('.json')
    if not r.is_file():return False
    assert read09(r)==dict(recipe=sha09(LOCK16),tag=tag,data=sha09(p))
    return True
def put16(tag,items):
    p=file16(tag);p.parent.mkdir(exist_ok=True)
    assert all(np.isfinite(x).all()for x in items.values())and not PRED16.exists()
    if p.exists():
        with np.load(p,allow_pickle=False)as f:
            assert set(f.files)==set(items)
            for k,v in items.items():np.testing.assert_allclose(v,f[k],rtol=.001,atol=.002)
    else:
        with p.open('xb')as f:np.savez(f,**items)
    frozen_file(p.with_suffix('.json'),dict(recipe=sha09(LOCK16),tag=tag,data=sha09(p)))
def required16():
    return ['heads','montage']+['shot-'+k for k in selection16()['test']]+['item-'+k for k in FAMILIES12]
def final16():
    fixed16()
    assert all(ok16(tag)for tag in required16())
    return dict(locked=sha09(LOCK16),images=sha09(DATA16/'test.json'),files={tag:sha09(file16(tag))for tag in required16()})
def read16(tag):
    assert ok16(tag)and sha09(file16(tag))==read09(PRED16)['files'][tag]
    with np.load(file16(tag),allow_pickle=False)as z:return dict(z)
def fork16(i):
    # A sloping, curved occluder and an offset second, thinner obstruction. Independent of object or labels.
    y,x=np.indices((384,384))
    phase=2*np.pi*(i*13%31)/31.
    u=x+.46*(y-192)*(-1 if i%2 else 1)+21*np.sin(y*.023+phase)-18*np.cos(phase)
    return (np.abs(u-164)<38)|(np.abs(u-276)<16)
def block16(n):
    return dict(photo=np.zeros((n,384,384),bool),stripe=np.broadcast_to(occlude15(),(n,384,384)),fork=np.stack([fork16(i)for i in range(n)]))
def make16(pics):
    sn=block16(len(pics));q=[]
    for cond in COND16:
        v=pics.copy();v[sn[cond]]=np.uint8([145,103,80]if cond=='stripe'else[62,149,169]);q.append(v)
    return np.concatenate(q)
def pair16(n):
    assert n==119
    idx=np.arange(n)
    return np.stack([idx,(idx+56)%n],1)
def joint16(pics):
    pair=pair16(len(pics))
    q=np.full((len(pair),384,384,3),149,'u1')
    for i,(u,v)in enumerate(pair):
        for j,k in enumerate((u,v)):
            q[i,96:288,192*j:192*j+192]=cv2.resize(pics[k],(192,192),interpolation=cv2.INTER_AREA)
    return q
def feeds16(encoder,rgb,bank,ix,names):
    d=combine15(bank,encoder,rgb,ix,names)
    out=signatures16(d)
    out['previous']=predict15('previous',d)
    return out
def keybank16(enc):
    # Regenerate from the nominal renders. No historical query pixels.
    rows=[reference_features15(enc[0],bank15('test',i)['ref'])for i in range(len(entities15('test')))]
    return {k:torch.as_tensor(np.stack([r[k]for r in rows]),device='cuda')for k in ('keys','include')}
def from_guide16(encoder,mesh):
    grey=np.stack([view15(mesh,ang,144)[:,:,0]for ang in VIEW15])
    return {k:torch.as_tensor(v[None],device='cuda')for k,v in reference_features15(encoder[0],grey).items()}
@torch.no_grad()
def phones16():
    torch.set_num_threads(2);cv2.setNumThreads(1)
    params=fixed16();start=perf_counter()
    assert not (DATA16/'truth.json').exists()and not PRED16.exists()
    split=selection16()['test'];n=sum(len(v)for v in split.values())
    assert len(split)==17 and n==119 and list(split)==[k for _,k in entities15('test')]
    pics=np.stack([field16('test',k,t,'image')for k in split for t in split[k]])
    raw=make16(pics)
    own=np.repeat(np.arange(17),7)
    groups=np.tile(own,len(COND16));enc=encoders15();bank=keybank16(enc)
    obs=feeds16(enc,raw,bank,np.arange(len(raw)),groups)
    put16('heads',{k:v.cpu().numpy()for k,v in obs.items()})
    req=own[pair16(n).reshape(-1)]
    assert (req[::2]!=req[1::2]).all()
    dual=feeds16(enc,joint16(pics),bank,np.repeat(np.arange(n),2),req)
    put16('montage',{k:v.cpu().numpy()for k,v in dual.items()})
    del enc,bank,dual
    oc=load_oc()
    for i,name in enumerate(split):
        tag='shot-'+name
        if ok16(tag):continue
        mesh=mesh15('test',i);a=Neutral15(mesh);model=Free15(a);x=footprint15(mesh)
        which=groups==i;im=raw[which]
        heads={k:v[which]for k,v in obs.items()}
        rgb=radio15(heads['previous'],im)
        old=record_pose15(a,rgb,screen(oc,rgb))
        outputs={'legacy__'+k:v for k,v in old.items()}
        for route in params['methods']:
            r=pose16(model,x,route,heads,im,oc)
            outputs.update({route+'__'+k:v for k,v in r.items()})
        put16(tag,outputs)
        print('single photo / striped / irregular',i+1,round(perf_counter()-start,1),flush=True)
if __name__=='__main__':
    if '--lock'in sys.argv:
        assert not (DATA16/'test.json').exists()and not PRED16.exists()
        frozen_file(LOCK16,choice16());print('frozen',fixed16()['primary'],fixed16()['dual'],sha09(LOCK16))
    if '--run'in sys.argv:phones16()
    if '--seal'in sys.argv:
        assert not (DATA16/'truth.json').exists()
        frozen_file(PRED16,final16());print('sealed',len(required16()),sha09(PRED16))
