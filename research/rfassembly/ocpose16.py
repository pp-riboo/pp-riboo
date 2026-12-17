"""Disentangle object identity, actual visible support and completion for camera registration only."""
from train16 import *
from range15 import *
EVAL16=S16/'dev-eval'
DEVCAM16=EVAL16/'camera.json'
DEVRESP16=EVAL16/'routes.json'
CONTROL16=['image15','target15']
TYPES16=['visible','fill','bridge','exclude']
ROUTES16=CONTROL16+[head+'-'+kind for head in VAR16 for kind in TYPES16]
def main16():
    return dict(modules={k:sha09(A/k)for k in ['ocpose16.py','freepose15.py','lens15.py','range15.py','lensdev15.py']},
         inputs=sha09(CACHE16/'dev.json'),selected=sha09(CHOICE15),
         heads={k:sha09(FIT16/k/'run.json')for k in VAR16},opt=learnbase16(),routes=ROUTES16,
         intent='Use the old camera search over the new silhouettes. Evaluate raw camera and covered camera independently. Never promote inferred shape into positive evidence on a site.')
def select16():
    a=read09(DEVRESP16)
    assert a['recipe']==main16()
    return a
def drawdev16(i):
    group,n=entities15('dev')[i]
    assert group=='scan'
    z=scene16('dev',i)
    take=np.flatnonzero(np.isin(z['tags'],['photo','rods','blocks','lobes']))
    assert np.array_equal(z['source'][take],np.arange(len(take)))
    raw=z['images'][z['source'][take]]
    truths=z['masks'][take]
    ids=frame_names(n)+selection16()['dev'][n]
    assert len(ids)*3==len(raw)
    return raw,truths,z['tags'][take],ids
def gradesrc16(i):
    raw,truth,kind,ids=drawdev16(i)
    name=entities15('dev')[i][1]
    c=[]
    for stem in ids:
        e,k=calibration16('dev',name,stem)if stem in selection16()['dev'][name]else pose_for_grading(name,stem)
        c.extend([(e,k)]*3)
    return c,truth,kind
def signatures16(d):
    feed={k:d[k]for k in ('index','request','token','unmodified','color','keys','include')}
    ret={}
    for k in VAR16:
        ret[k+'15']=predict15(asset15(k),feed)
        ret[k]=prediction16(model16(k),feed)
    return ret
def evidence_path16(i):return EVAL16/f'head-{i:02}.npz'
def dev_setup16():
    assert not LOCK16.exists()
    torch.set_num_threads(2);cv2.setNumThreads(1)
    frozen_file(EVAL16/'recipe.json',main16())
    v,m=join16('dev')
    result=signatures16(v)
    hashes=[]
    for i,n in enumerate(verified15()['development']['dev']):
        scope=(m['group']==i)&np.isin(m['condition'],['photo','rods','blocks','lobes'])
        a={k:z[scope].cpu().numpy()for k,z in result.items()}
        p=evidence_path16(i)
        if not p.exists():
            with p.open('xb')as f:np.savez(f,**a)
        else:
            with np.load(p)as raw:
                for k,z in a.items():np.testing.assert_allclose(z,raw[k],rtol=.001,atol=.002)
        hashes.append(sha09(p))
    frozen_file(DEVRESP16,dict(recipe=main16(),outputs=hashes))
def predictions16(i):
    p=evidence_path16(i)
    assert select16()['outputs'][i]==sha09(p)
    with np.load(p,allow_pickle=False)as q:return {k:torch15(v)for k,v in q.items()}
def surfaces16(route,outputs,images,oc):
    if route in CONTROL16:
        fg=outputs[route]
        obs=radio15(fg,images)
        return obs,screen(oc,obs),fg
    k,mode=route.split('-')
    visible,full,block=outputs[k].float().unbind(1)
    if mode=='visible':
        obs=radio15(visible,images)
        return obs,screen(oc,obs),visible
    if mode=='fill':
        return radio15(full,images),block[:,None]*.10,full
    # Localize uncertainty. An unexplained dark spot by itself is not an occluder.
    between=(full-visible).clamp(0.,1.)
    unreliable=(block*1.13+between*.2).clamp(0.,1.)*(1-visible)
    if mode=='bridge':
        score=(visible+.75*between).clamp(0.,1.)
        return radio15(score,images),unreliable[:,None]*.62,full
    if mode=='exclude':
        return radio15(visible,images),unreliable[:,None]*.98,full
    raise ValueError('unsupported mode')
def pose16(model,x,name,heads,images,oc):
    obs,occ,full=surfaces16(name,heads,images,oc)
    arr=record_pose15(model,obs,occ)
    r=ranged15(x,K15(),arr['pose'],full.cpu().numpy(),read09(CHOICE15)['chosen'])
    r.update(pose=arr['pose'],quality=arr['quality'],other=arr['backup'])
    return r
def pose_file16(i):return EVAL16/f'routes-{i:02}.npz'
def rankpose16(scores):
    # Each component is fixed before running the training/development comparison.
    return .42*scores['photo']['utility']+.19*scores['rods']['utility']+.195*scores['blocks']['utility']+.195*scores['lobes']['utility']
def summarize_pose16(rows,types):
    kind=np.concatenate(types);q=unite15(rows);base={}
    for k in ['photo','rods','blocks','lobes','partial','all']:
        sel=kind!='photo'if k=='partial'else np.ones(len(kind),bool)if k=='all'else kind==k
        base[k]=scorecam15({s:v[sel]for s,v in q.items()})
    return dict(sections=base,utility=rankpose16(base))
def objects16(data,prefix):
    return {k[len(prefix)+2:]:v for k,v in data.items()if k.startswith(prefix+'__')}
@torch.no_grad()
def development16():
    torch.set_num_threads(2);cv2.setNumThreads(1)
    assert not LOCK16.exists()
    if not DEVRESP16.exists():dev_setup16()
    plan=select16()
    oc=load_oc();stat={k:[]for k in ROUTES16};files=[];tags=[];start=perf_counter()
    for i,n in enumerate(verified15()['development']['dev']):
        p=pose_file16(i)
        heads=predictions16(i)
        mesh=mesh15('dev',i);x=footprint15(mesh);world=world15(scan(n)[0])
        images=drawdev16(i)[0]
        if not p.exists():
            mdl=Free15(Neutral15(mesh));outputs={}
            for k in ROUTES16:
                val=pose16(mdl,x,k,heads,images,oc)
                for key,value in val.items():outputs[k+'__'+key]=value
            with p.open('xb')as f:np.savez(f,**outputs)
        files.append(sha09(p))
        camera,gt,kind=gradesrc16(i);tags.append(kind)
        with np.load(p,allow_pickle=False)as f:responses=dict(f)
        for k in ROUTES16:
            row=objects16(responses,k)
            assert np.all(np.isfinite(row['rot']))and len(row['rot'])==len(images)
            stat[k].append(observed15(x,world,camera,gt[:,1]>=128,row))
        print('dev phones',i+1,'of 10','sec',round(perf_counter()-start,1),flush=True)
    report={k:summarize_pose16(v,tags)for k,v in stat.items()}
    for k,r in report.items():
        q=r['sections']
        print(k,round(r['utility'],4),'n',q['all']['n'],'both',*(q[s]['both']for s in ['photo','rods','blocks','lobes','partial']),
             'hard',q['all']['hard'],'add10',q['all']['add10'],flush=True)
    chosen=max(ROUTES16,key=lambda k:report[k]['utility'])
    frozen_file(DEVCAM16,dict(source=sha09(DEVRESP16),cases=files,summary=report,winner=chosen))
    print('dev leader',chosen,flush=True)
if __name__=='__main__':development16()
