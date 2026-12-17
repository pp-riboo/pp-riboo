"""Register RGB against a pre-rendered 3D template bank, leaving fine verification and selection separate."""
from atlas69 import *
from reader37 import see37,rank37
from query37 import check37,streams37,readchoice37,sort37
from geometry29 import packedge29
from inspect47 import read47,chosen47
from focus67 import review_keys,rawpic
from functools import lru_cache
D=P/'v69'
@lru_cache(1)
def bank69():
    proof=rd(K/'locked.json')
    assert rd(K/'setup.json')==rules69() and proof['settings']==filehash(K/'setup.json')
    rot=angles69()
    assert len(rot)==proof['n']
    n=len(rot);names=book37('build')
    dest=torch.empty((len(names),n,10,CFG['width']**2),device='cuda',dtype=torch.float16)
    for j,k in enumerate(names):
        path=K/(k+'.npy')
        assert filehash(path)==proof['files'][k]
        entry=np.load(path,allow_pickle=False)
        dest[j].copy_(torch.as_tensor(entry.reshape(n,10,-1)))
    dest.div_(127.)
    dest=dest.view(-1,10,dest.shape[-1])
    layout=[dest[:,lo:hi].flatten(1).contiguous()for lo,hi in [(0,1),(1,4),(4,5),(5,10)]]
    return NS(mask=layout[0],normal=layout[1],edge=layout[2],paint=layout[3],mass=layout[0].float().sum(1).reshape(1,-1),rot=rot,stages=names)
@lru_cache(96)
def hull69(stage):
    g=model37(stage)
    return f29(packedge29(g.x,g.t))
def query_coarse(images,obs,need_pose=False):
    with torch.inference_mode():
        return scores69(images,obs,need_pose)
def scores69(images,obs,need_pose):
    lib=bank69()
    im=imagefields36(images,obs,CFG)
    n=len(images);nc=len(lib.stages);nv=len(lib.rot)
    def score(u,v):return (u.flatten(1).half()@v.T).float()
    collected=[]
    # Bound RAM on a local GPU when several proposals are checked together.
    for x in range(0,nc,8):
        sl=slice(x*nv,(x+8)*nv);m=lib.mask[sl];mass=lib.mass[:,sl]
        hit=score(im.mask,m)
        coverage=score(im.cover,m);quality=score(im.quality,m)
        area=im.area.reshape(-1,1)
        agree=2.*hit/(area+mass-.28*coverage+.001)
        norm=(score(im.norm,lib.normal[sl])-.64*quality)/(hit+.13*mass+4.)
        edge=score(im.edge,lib.edge[sl])/(hit+6.)
        color=(score(im.paint,lib.paint[sl])-.37*quality)/(hit+.10*mass+4.)
        merits=agree+CFG['normal']*norm+CFG['edge']*edge+CFG['paint']*color
        mat=merits.view(n,im.boxes.size(1),-1)-im.cost[:,:,None]
        best,step=mat.max(1)
        collected.append((best.reshape(n,-1,nv),step.reshape(n,-1,nv)))
    vs=torch.cat([r[0]for r in collected],1)
    if not need_pose:return vs.amax(2).cpu().numpy()
    where=torch.cat([r[1]for r in collected],1)
    choice=diverse29(vs.view(-1,nv),lib.rot,CFG['keep'],CFG['separation']).view(n,nc,-1)
    score0=vs.gather(2,choice)
    moves=where.gather(2,choice)
    boxes=im.boxes[torch.arange(n,device='cuda')[:,None,None],moves]
    rot=lib.rot[choice]@tilt29(boxes[...,:2].reshape(n,-1,2),CFG['focus']).reshape(n,nc,-1,3,3)
    t=torch.zeros((*rot.shape[:3],3),device='cuda')
    stage_ids=score0[:,:,0].cpu().numpy()
    use=np.argsort(-stage_ids,kind='stable',axis=1)[:,:9]
    for j in np.unique(use):
        t[:,j]=translation29(hull69(lib.stages[j]),rot[:,j],boxes[:,j],CFG['focus'])
    return dict(rot=rot.cpu().numpy(),t=t.cpu().numpy(),score=score0.cpu().numpy(),box=boxes.cpu().numpy())
def fastsearch(engine,rgb,obs=None):
    initialize37()
    if obs is None:obs=see37(rgb,engine.vision)
    base=query_coarse(rgb,obs,True)
    memo,fitted,nearby=check37('build',rgb,obs,base)
    name,cut=readchoice37()
    scores=streams37(base,memo,fitted,nearby)[name]
    ranked,gaps=sort37(scores)
    names=book37('build')
    rows=[dict(rank=[names[int(k)]for k in r],gap=float(g),score=float(scores[i,r[0]]),accept=bool(g>cut),automatic=False) for i,(r,g)in enumerate(zip(ranked,gaps))]
    return rows,obs
def dev():
    initialize37()
    tic=time.perf_counter();e=chosen47();bank69()
    print('initialized',round(time.perf_counter()-tic,1),flush=True)
    names=book37('build')
    tests=[]
    for k in names:
        with np.load(S/'views/dev'/(k+'.npz'),allow_pickle=False)as f:tests.append(f['rgb'][0])
    rgb=np.stack(tests);result=[]
    out=D/'pose-dev'
    save(out/'plan.json',dict(spec=src('fast69','atlas69'),templates=filehash(K/'locked.json'),views=filehash(S/'views/index.json'),input='First new synthetic development angle of each of the 96 manual states. No previous photo or test cases.',automatic=False))
    for j in range(0,len(rgb),6):
        path=out/(str(j)+'.json')
        if not path.exists():
            data,_=fastsearch(e,rgb[j:j+6]);save(path,data)
        result.extend(rd(path))
        if j%24==0:print('stages',len(result),'in',round(time.perf_counter()-tic,1),'s',flush=True)
    correct=[r['rank'][0]==k for k,r in zip(names,result,strict=True)]
    top3=[k in r['rank'][:3]for k,r in zip(names,result)]
    q=dict(top1=sum(correct),top3=sum(top3),total=len(names),shown=sum(r['accept'] for r in result),wrong_shown=sum(r['accept']and not ok for r,ok in zip(result,correct)))
    save(out/'amounts.json',q)
    print(q,round(time.perf_counter()-tic,1),'s',flush=True)
if __name__=='__main__':dev()
