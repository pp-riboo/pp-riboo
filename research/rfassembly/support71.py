"""Compare two physically related guide states on each RGB, with special attention to changed geometry."""
from join71 import *
from types import SimpleNamespace as NS
from ribbon30 import reference30,projection30
from forecast34 import confidence34
FOLDER=U/'support'
def project(g,ref,q,i):
    lens=NS(side=192,fx=float(q['focal'][i,0])*96.,pp=np.float64([96.,96.]))
    r=q['rot'][i,0];v=q['t'][i,0]
    proj=projection30(ref,lens,r,v)
    p=g.x@r+v
    uv=p[:,:2]/p[:,2,None]*lens.fx+lens.pp
    return proj,np.mean(np.all((uv>=0.)&(uv<192),axis=1))
def within(obs,img,src,goal,b,g,q,r,i,valid):
    if not valid:return [0.]*15
    before,_=project(b,src,q,i)
    after,on=project(g,goal,r,i)
    zone=np.isin(after.ids,g.added)
    growing=zone&~before.mask
    within=zone&before.mask
    if zone.sum()<3:return [0.]*15
    fg=np.float32(obs[0]);shape=np.float32(obs[1])
    vis=1.-np.float32(obs[2])
    rgb=cv2.resize(img,(192,192),interpolation=cv2.INTER_AREA).astype('f')/255
    def mean(x,mask):
        count=mask.sum()
        return float(np.sum(x[mask])/(count+4.))
    def chroma(x):return (x-x.mean(-1,keepdims=True))/(.12+x.mean(-1,keepdims=True))
    def distance(p,mesh):
        material=np.float32(mesh.palette[p.ids])/255
        diff=chroma(material)-chroma(rgb)
        color=np.exp(-1.8*np.sum(diff*diff,axis=2)-2.8*(rgb.mean(2)-material.mean(2))**2)
        angular=np.sum(p.norm*np.float32(obs[5:8]).transpose(1,2,0),2)
        return color,angular
    ref1,d1=distance(before,b);ref2,d2=distance(after,g)
    inner=cv2.erode(growing.astype('u1'),np.ones((3,3),'u1'))>0
    return [on,np.log1p(zone.sum()),zone.sum()/max(1,after.mask.sum()),growing.sum()/max(1,zone.sum()),
        mean((1-2*fg)*vis,growing),mean((1-2*shape)*vis,growing),mean((1-2*fg)*vis,inner),
        mean(1-vis,zone),mean(fg*vis,zone),mean(ref1-ref2,within),mean(d1-d2,within),
        mean(ref2,zone),mean(d2,zone),mean(ref2,growing),mean(fg,before.mask&~zone)]
def extract(b,g,ims,obs,left,right):
    assert len(left['rot'])==len(right['rot'])==len(ims)
    pl,fl=lift49(g,b,left)
    pr,fr=lift49(b,g,right)
    ref1,ref2=reference30(b),reference30(g)
    fg=obs['combined']if isinstance(obs,dict)else obs
    out=np.float32([within(fg[i],img,ref1,ref2,b,g,left,pl,i,fl[i])for i,img in enumerate(ims)])
    orig=np.float32([within(fg[i],img,ref1,ref2,b,g,pr,right,i,fr[i])for i,img in enumerate(ims)])
    a=left['tuned_quality'].astype('f');v=right['tuned_quality'].astype('f')
    support1=confidence34(left);support2=confidence34(right)
    # No stage, filenames, step numbers, metadata, exact cameras or labels enter the learned vector.
    quality=np.column_stack([a-v,left['quality'][:,0]-right['quality'][:,0],left['color'][:,0]-right['color'][:,0],
        left['initial'][:,0]-right['initial'][:,0],support1-support2])
    common=np.column_stack([np.maximum(a,v),np.max([support1,support2],axis=0)])
    x=np.column_stack([quality,common,out,orig]).astype('f')
    assert x.shape==(len(ims),49)and np.isfinite(x).all()
    return dict(x=x,prior=support1,goal=support2,prev_ok=fl,goal_ok=fr,visible=out[:,0],
        valid_zone=out[:,1]>=np.log(25.),visible_goal=orig[:,0],valid_final=orig[:,1]>=np.log(25.))
def lock():
    return dict(source=src('support71','ribbon30','forecast34','join71','predecessor49'),
            method='Compare RGB and model masks, matched colors, normals, co-visibility and connected additions projected with both estimated cameras. Filter invisible predictions separately. Only manual synthetic train/dev available to model selection.',
            inputs=filehash(J/'recipe.json'))
def load(z,k):
    with np.load(J/z/(k+'.npz'))as q:
        obs=q['obs']
        def take(name):return {j[2:]:q[j] for j in q.files if j.startswith(name+'_')}
        return obs,take('b'),take('g')
def store(z):
    initialize37();save(FOLDER/'recipe.json',lock());t=time.perf_counter()
    jobs=links71()
    assert z in ('train','dev','partial')
    if z=='partial':z='train'
    available={}
    for i,(k,pre) in enumerate(jobs.items()):
        source=J/z/(k+'.npz')
        if not source.exists():continue
        f=FOLDER/z/(k+'.npz')
        if not f.exists():
            ims,_=examples71(z,k)
            obs,left,right=load(z,k)
            evidence=extract(model37(pre),model37(k),ims,obs,left,right)
            archive(f,**evidence,alignment=np.array(filehash(source)))
        available[k]=filehash(f)
        if i%8==0:print(z,i+1,len(jobs),round(time.perf_counter()-t,2),flush=True)
    if len(available)==len(jobs)and (J/(z+'.json')).exists():
        original=rd(J/(z+'.json'))['files']
        for name in available:
            with np.load(FOLDER/z/(name+'.npz'))as q:assert q['alignment'].item()==original[name]
        save(FOLDER/(z+'.json'),dict(files=available,recipe=filehash(FOLDER/'recipe.json')))
    print(z,len(available),'ready',flush=True)
if __name__=='__main__':
    for z in sys.argv[1:]:store(z)
