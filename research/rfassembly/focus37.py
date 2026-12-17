"""Calibrate candidate stages from the photograph. Only projected evidence and contours are used."""
from reader37 import *
from refocus35 import trace35,reference30,window30,refine30,projection30,FINE30,RECIPE35
from pose32 import color32
from ribbon30 import vector30
OPT37=S37/'fit'
SOLVE37=OPT37/'form.json'
OPTIONS37=dict(candidates=3,rotations=2,cycles=6,focus=CAM32['base'],fine=1,
     policy='Top three predicted manual stages. Fit two views per candidate against predicted surface, raw color and edges. Allow local focal compensation. No exact camera or stage input. Target specification is a separate operation.')
def recipe37():
    assert read09(BASIS37)==acquisition37()
    return dict(parameters=OPTIONS37,external=sha09(BASIS37),refiner=sha09(RECIPE35),source=codes24('focus37 reader37 refocus35 pose32 fitline30 ribbon30'))
def top37(memo,k=OPTIONS37['candidates']):
    rel=preferred36(memo['rank'][:,:,0],k)
    keys=np.take_along_axis(memo['choice'],rel,axis=1)
    return rel,keys
def project_weight37(g,mesh,window,r,t,f):
    window.fx=window.scale*f;window.focal=f
    raw=projection30(mesh,window,r,t)
    return color32(g,raw,window)
def tune37(g,image,obs,which,angles,locations,prior,info=OPTIONS37):
    mesh=reference30(g)
    f=info['focus']
    config=dict(FINE30,focus=f,cycles=info['cycles'],candidates=min(info['rotations'],len(angles)))
    win=window30(image,obs,which,config)
    raw=refine30(mesh,win,angles,locations,config)
    agreement=np.float64([project_weight37(g,mesh,win,r,t,f)for r,t in zip(raw['rot'],raw['t'],strict=True)])
    first=prior[:len(agreement)]
    best=raw['signals'][:,0]+.37*agreement+.46*first
    top=np.argsort(-best,kind='stable')[:info['fine']]
    survivors=[]
    for k in top:
        record=trace35(mesh,image,obs,which,raw['rot'][k],raw['t'][k],f)
        r,t,lens=[record[n]for n in ('rot','t','focal')]
        rgb=project_weight37(g,mesh,win,r,t,lens)
        quality=record['signals'][0]+.38*rgb+.37*first[k]
        survivors.append(dict(rot=r,t=t,focal=lens,signals=record['signals'],color=rgb,merit=quality,rank=k,
                    contour=raw['signals'][k,0],primary=prior[0],initial=first[k],base_rot=raw['rot'][k],base_t=raw['t'][k]))
    return max(survivors,key=lambda p:p['merit'])
def tight37(g,ids,at,relative,cache,rgb,obs):
    vals=[]
    for i,slot in zip(ids,at,strict=True):
        j=relative[i,slot]
        r=tune37(g,rgb[i],obs,i,cache['rot'][i,j],cache['t'][i,j],cache['rank'][i,j])
        vals.append(r)
    return {k:np.stack([q[k]for q in vals])for k in vals[0]}
def combine37(picked,records):
    out={'picked':picked}
    filled=np.zeros_like(picked,bool)
    for j,rec in records:
        x=rec['indices'];y=rec['orders']
        assert np.all(picked[x,y]==j)and not filled[x,y].any()
        for k,v in rec.items():
            if k in ('indices','orders'):continue
            if k not in out:out[k]=np.zeros((*picked.shape,*v.shape[1:]),dtype=v.dtype)
            out[k][x,y]=v
        filled[x,y]=True
    assert filled.all()and np.allclose(np.linalg.det(out['rot']),1.,atol=.0002)
    return out
def stabilize37(z):
    if z=='build':assert LOCK37.exists()
    seed25(SEED29);cv2.setNumThreads(1);torch.set_num_threads(2)
    frozen_file(SOLVE37,recipe37())
    tic=perf_counter();source=sha09(RANK37/(z+'.json'))
    rgb=bank37(z);obs=readsignals37(z);data=readrank37(z)
    rel,picked=top37(data)
    records=[];total=0
    for i,stage in enumerate(book37(z)):
        x,y=np.where(picked==i)
        if not len(x):continue
        f=OPT37/z/(stage+'.npz');m=f.with_suffix('.json')
        if not m.exists():
            q=tight37(model37(stage),x,y,rel,data,rgb,obs)
            h=save30(f,dict(**q,indices=x,orders=y),S37)
            frozen_file(m,dict(base=source,stamp=sha09(SOLVE37),digest=h))
        label=read09(m)
        assert label['base']==source and label['stamp']==sha09(SOLVE37)
        block=load30(f,label['digest'])
        records.append((i,block));total+=len(x)
        if i<2 or(i+1)%4==0:print('projecting',z,stage,total,'/',picked.size,int(perf_counter()-tic),'s',flush=True)
    merged=combine37(picked,records)
    sig=save30(OPT37/(z+'.npz'),merged,S37)
    frozen_file(OPT37/(z+'.json'),dict(hash=sig,base=source,logic=sha09(SOLVE37)))
    print('fitted',z,total,'stage hypotheses',flush=True)
def fitted37(z):
    q=read09(OPT37/(z+'.json'))
    assert q['logic']==sha09(SOLVE37)and q['base']==sha09(RANK37/(z+'.json'))
    return load30(OPT37/(z+'.npz'),q['hash'])
def fitted_trial37():
    proposals=fitted37('control')
    profiles={'contour':proposals['contour'],'merit':proposals['merit'],'rgb':proposals['color']}
    ranks={k:np.take_along_axis(proposals['picked'],preferred36(v,3),axis=1)for k,v in profiles.items()}
    print('control fitting',gallery_rank37(bank37('control',True),book37('control'),ranks),flush=True)
if __name__=='__main__':
    for x in sys.argv[1:]:
        if x=='trial':fitted_trial37()
        else:stabilize37(x)
