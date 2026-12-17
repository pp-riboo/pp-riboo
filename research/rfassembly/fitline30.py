"""Tighten pose with oriented local correspondences before using the placement to identify an individual brick."""
from ribbon30 import *
from pilot29 import observation29,initial_read29,square_camera29,roots29
def evaluation30(frame,q,pts,move):
    m=frame.mask
    if not m.any()or len(pts.uv)<2:return np.float64([-4.,0.,0.,0.,0.,0.,0.])
    prob=q.fg
    missed=q.cover[m].sum()
    shared=prob[m].sum()
    area=m.sum()
    overlap=2.*shared/max(1.,area-.18*missed+prob.sum())
    mask=(q.quality[m]*.42+.58)*q.visible[m]*(1.-q.cover[m])
    signed=np.sum(q.normal[m]*frame.norm[m],1).clip(-1.,1.)
    angular=(np.clip(signed-.59,-.95,.41)*mask).sum()/(shared+.11*area+2.)
    rim=pts.rim>.5
    def average(a,where):
        return float(np.mean(a[where]))if where.any()else 0.
    outside=average(move.agree,rim)
    inner=average(move.agree,~rim)
    agree=average(move.edge,rim)
    inside=average(move.edge,~rim)
    score=overlap+.53*angular+.40*outside+.235*inner+.11*agree+.12*inside
    return np.float64([score,overlap,angular,outside,inner,agree,inside])
def trace30(model,q,R,T,settings=FINE30):
    paths=[];r=np.float64(R);t=np.float64(T)
    for j in range(settings['cycles']+1):
        frame=projection30(model,q,r,t)
        pts=correspondences30(frame,t,settings)
        phase=1.-j/settings['cycles']
        rad=int(round(2.7+7.3*(phase**1.34)))
        if not len(pts.z):
            paths.append((r,t,np.float64([-4.,0.,0.,0.,0.,0.,0.])))
            break
        proposed=ribbons30(q,pts,rad,.61)
        grade=evaluation30(frame,q,pts,proposed)
        paths.append((r,t,grade))
        if j>=settings['cycles']:break
        r,t,delta=step30(q,pts,r,t,proposed,j)
        if delta<.000025:break
    # Evaluate all contenders using the same central width. A large early search radius must not be rewarded.
    return paths
def refine30(model,q,rot,t,settings=FINE30):
    origin=[];result=[];index=[];bonus=[]
    for r,v in zip(rot[:settings['candidates']],t[:settings['candidates']],strict=True):
        trials=trace30(model,q,r,v,settings)
        start=trials[0]
        k=int(np.argmax([a[2][0]for a in trials]))
        origin.append(start);result.append(trials[k]);index.append(k)
        bonus.append((trials[k][2]-start[2]).tolist())
    def pack(log):
        r,t,p=map(np.stack,zip(*log))
        return dict(rot=r,t=t,signals=p)
    data=pack(result)
    data.update({'before_'+k:v for k,v in pack(origin).items()})
    data['step']=np.int32(index);data['bonus']=np.float64(bonus)
    return data
def partial30(g,frames,obs,estimate,settings=FINE30,limit=None):
    items=[];t=perf_counter()
    model=reference30(g)
    if limit is not None:frames=frames[:limit]
    for i,image in enumerate(frames):
        q=window30(image,obs,i,settings)
        p=refine30(model,q,estimate['rot'][i],estimate['t'][i],settings)
        items.append(p)
    return {k:np.stack([q[k]for q in items])for k in items[0]}
def demo30(count=5):
    # Purposely known cameras in a synthetic unit test. These are not predictions on a physical assembly.
    from geometry29 import world29,exact29
    g=world29('0023');model=reference30(g)
    rng=np.random.default_rng(SEED30)
    t=perf_counter()
    diffs=[];ratios=[]
    for j in range(count):
        R=Rotation.random(random_state=rng).as_matrix()
        T=np.float64([rng.uniform(-.27,.27),rng.uniform(-.27,.27),rng.uniform(1.65,3.22)])
        ref=exact29(g,R,T,768)
        c=(.57+.41*ref.normal[:,:,2]-.39*ref.normal[:,:,1]+.28*ref.normal[:,:,0])*166.
        rgb=np.clip(np.where(ref.mask,c,63),0.,245.)
        photo=np.repeat(rgb[:,:,None],3,axis=2)
        photo=np.uint8(blur30(photo,1.1))
        zero=np.zeros_like(c)
        p=np.dstack([ref.mask,ref.mask,zero,zero,ref.mask,ref.normal])
        q0=np.stack([cv2.resize(blur30(a.astype('f'),2.8),(192,192))for a in p.transpose(2,0,1)])
        from observe28 import extent28
        box,_=extent28(q0[:1])
        obs=dict(box=box,combined=q0[None])
        w=window30(photo,obs,0)
        r=R@cv2.Rodrigues(rng.normal(0.,.047,3))[0]
        shift=T+rng.normal(0.,.014,3)
        trials=trace30(model,w,r,shift)
        def rate(r,t):
            p=g.x@r+t
            ideal=g.x@R+T
            v=192.*FOCAL29*(p[:,:2]/p[:,2:]-ideal[:,:2]/ideal[:,2:])
            return float(np.mean(np.linalg.norm(v,axis=1)))
        errors=np.array([rate(a,b)for a,b,c in trials])
        best=int(np.argmax([v[2][0] for v in trials]))
        diffs.append(errors[best]-errors[0]);ratios.append(errors[best]/errors[0])
        print('synthetic test',j,'px',np.round(errors,2),'best',best,flush=True)
    print('mean delta',round(float(np.mean(diffs)),3),'median ratio',round(float(np.median(ratios)),3),'seconds',round(perf_counter()-t,2),flush=True)
if __name__=='__main__':
    cv2.setNumThreads(1);demo30()
