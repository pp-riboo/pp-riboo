"""Independent focal refinement on the best pose of an intact CAD projection.
Fit log focal while compensating z for the actual distance/focal ambiguity.
"""
from peeling35 import *
from ribbon30 import differential30
CONFIG35=dict(FINE30,window=296,outline=680,interior=1024,extra=1.29,cycles=7)
FOCUS35=S35/'cameras'
RECIPE35=FOCUS35/'preparation.json'
def focus_rule35():
    return dict(initial=sha09(RULE33),pose=sha09(FORM35),parameters=CONFIG35,
          setup=codes24('refocus35 ribbon30 fitline30 pose32 cameras33 fitted35'),
          logic='Single estimated RGB camera, no measured intrinsics. 7-parameter local least squares. Covariant log focal and log distance with independent translation residue. Only input edges, intact geometry, and predicted surface. No change labels used in solving.')
def increment35(q,pts,r,t,h):
    if len(pts.z)<36 or np.sum(h.weight)<2.:return r,t,q.focal,False
    j=differential30(q,pts,t)
    # The first-order change in apparent size disappears under a simultaneous change in f and z at object center.
    df=((pts.uv-q.pp)*pts.vec).sum(1)+j[:,5]*t[2]
    j=np.column_stack([j,df])
    w=h.weight.astype('d')*(.80+.20*pts.rim)
    dx=h.dx.astype('d')
    damp=(j*j*w[:,None]).sum(0)*np.float64([.009,.009,.009,.007,.007,.007,.015])+np.float64([4.,4.,4.,12.,12.,10.,15.])
    def solve(a):
        return np.linalg.solve(j.T@(a[:,None]*j)+np.diag(damp),j.T@(dx*a))
    step=solve(w)
    for i in range(2):
        diff=np.abs(j@step-dx)
        w2=w/(1.+(diff/max(.55,.24+1.45*np.median(diff)))**2)
        step=solve(w2)
    step*=min(1.36,.07/max(.00001,np.linalg.norm(step[:3])),.13/max(.0001,np.linalg.norm(step[3:6])),.18/max(.001,abs(step[6])))
    focal=np.clip(q.focal*math.exp(step[6]),1.02,9.50)
    off=t+step[3:6]
    off[2]*=focal/q.focal
    if off[2]<.545 or off[2]>50.:return r,t,q.focal,False
    return r@cv2.Rodrigues(step[:3])[0].T,off,float(focal),bool(np.linalg.norm(step)>.0003)
def trace35(ref,image,obs,j,rot,t,focal):
    cfg=dict(CONFIG35,focus=focal)
    inp={k:obs[k]for k in ('box','combined')}
    q=window30(image,inp,j,cfg)
    r=np.float64(rot);v=np.float64(t)
    best=None
    for k in range(cfg['cycles']+1):
        draw=projection30(ref,q,r,v)
        pts=correspondences30(draw,v,cfg)
        rad=[8,7,6,5,4,4,3,3][k]
        if not len(pts.z):
            if best is None:return dict(rot=r,t=v,focal=focal,signals=np.float64([-4.,0.,0.,0.,0.,0.,0.]),iteration=0,gain=0.,weight=0.)
            break
        h=ribbons30(q,pts,rad,.57)
        val=evaluation30(draw,q,pts,h)
        if k==0:origin=val[0]
        score=float(val[0]-.0035*abs(math.log(q.focal/focal)))
        if best is None or score>best[0]:
            best=(score,dict(rot=r,t=v,focal=q.focal,signals=val,iteration=k,gain=score-origin,weight=float(h.weight.sum()/len(h.weight))))
        if k==cfg['cycles']:break
        r,v,new,alive=increment35(q,pts,r,v,h)
        if not alive:break
        q.fx=q.scale*new;q.focal=new
    return best[1]
def solve35(g,rgb,obs,details,styles):
    ref=reference30(g)
    index=np.arange(len(rgb));out={}
    memo={}
    for key in styles:
        ranks=camera_keys34(details,3,key=='color')
        picked=ranks['original'][:,0]
        data=[]
        for j,m in enumerate(picked):
            if (j,m)not in memo:
                memo[j,m]=trace35(ref,rgb[j],obs,j,details['rot'][j,m],details['t'][j,m],float(details['focal'][j,m]))
            data.append(memo[j,m])
        row={k:np.stack([q[k]for q in data])for k in data[0]}
        row['primary']=picked
        for k,v in row.items():out[key+'__'+k]=v
    return out
def break35(q,key):
    return {k.split('__',1)[1]:v for k,v in q.items()if k.startswith(key+'__')}
def source35(z,i):
    if z=='train':return sha09(location35(i).with_suffix('.json'))
    if z in ('dev','next'):return sha09(CAMS33/z/('%03d.json'%i))
    return source34(z)
def paths35(z,i):
    return FOCUS35/z/(str(i)+'.npz')
def obtain35(model,z,i):
    if z=='train':
        g=assembly32(reserve25()[z][i])
        rgb=public32(z,i);old=record35(i);obs=old
    else:
        g,old,rgb=views34(z,i)
        if z in ('dev','next'):obs=many28(model,rgb)
        else:
            name={'history':'history','bird':'train','unicorn':'dev'}[z]
            obs=real_read32(name,i,['box','combined'])
    return g,rgb,old,obs
def scenes35(z):
    return list(range(len(reserve25()['train'])))if z=='train'else lesson34(z)
def build35(z,partial=False):
    assert z in ('dev','train','history','next','bird','unicorn')
    if z!='dev':assert (FOCUS35/'dev.json').is_file()
    if z in ('next','history'):assert (S35/'published.json').is_file()
    seed25(SEED29);cv2.setNumThreads(1);torch.set_num_threads(2)
    frozen_file(RECIPE35,focus_rule35())
    model=latest28()if z in ('dev','next')else None
    tic=perf_counter();records={}
    for j,i in enumerate(scenes35(z)):
        if z=='train'and not location35(i).with_suffix('.json').is_file()and partial:break
        f=paths35(z,i);p=f.with_suffix('.json')
        if not p.is_file():
            g,rgb,old,obs=obtain35(model,z,i)
            data=solve35(g,rgb,obs,old,kinds34(z,i))
            h=save30(f,data,S35)
            frozen_file(p,dict(method=sha09(RECIPE35),seed=source35(z,i),digest=h,images=hashlib.sha256(np.stack(rgb).tobytes()).hexdigest()))
        q=read09(p)
        assert q['method']==sha09(RECIPE35)and q['seed']==source35(z,i)and q['digest']==sha09(f)
        records[str(i)]=sha09(p)
        if not j or (j+1)%8==0:print('refocused',z,j+1,int(perf_counter()-tic),'s',flush=True)
    if len(records)==len(scenes35(z)):
        frozen_file(FOCUS35/(z+'.json'),dict(method=sha09(RECIPE35),payload=records))
    print('refocusing',z,'done',len(records),flush=True)
def refocused35(z,i,key):
    f=paths35(z,i);q=read09(f.with_suffix('.json'))
    assert q['method']==sha09(RECIPE35)and q['seed']==source35(z,i)
    return break35(load30(f,q['digest']),key)
if __name__=='__main__':
    for x in sys.argv[1:]:build35(x.split(':')[0],':'in x)
