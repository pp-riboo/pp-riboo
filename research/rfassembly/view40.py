"""Plan a second look using only the expected 3D. No photo, detector output, camera label or user data."""
from books37 import *
from look23 import basis23
from predict30 import save30,load30
from time import perf_counter
S40=P/'v40'
POLICY40=S40/'protocol.json'
BANK40=S40/'angles'
FINAL40=S40/'planned.json'
VIEWS40=[[36,32]]+[[yaw,elevation]for elevation in [13,37,61]for yaw in range(0,360,45)]+[[0,82]]
PROTOCOL40=dict(size=164,angles=VIEWS40,focal=2.4,fill=.765,
   strategy='Select a visible direction for currently added sites or specifically requested parts. Use expected area and normal / material contrast to the object behind each part. Favor newly accessible sites on the second shot and avoid repeated viewing directions. The installed part, not a user photo, defines this preview. Camera position is relative to the digital model.',
   control='Fixed 36 degree azimuth and 32 degree elevation. Compare a single planned view and a complementary view at the same nominal framing. Positive elevations only. No camera labels, no CAD motion correction or real-world stability assumptions.',
   verification='After locking the angle choices, independently rasterize at 384 and test in perturbed views. At least 24 visible pixels and at least 10 inside the expected part varying by 8 levels after a one-part removal. Report repeated joined assemblies and unique physical slots separately. No automatic approval.')
def design40():
    return dict(policy=PROTOCOL40,model=sha09(INDEX37),script=codes24('view40 books37 peeling35 layout23 geometry29 look23'))
def camera40(g,yaw,elevation,roll=0.,focal=2.4,fill=.765,cx=0.,cy=0.):
    r=basis23(yaw,-elevation,roll).T
    xyz=g.x@r
    z=.5*focal*float(np.ptp(xyz[:,:2],axis=0).max())/fill
    t=np.float32([0,0,max(.61,z)])
    for _ in range(9):
        v=xyz+t;uv=v[:,:2]*(focal/v[:,2,None].clip(.02))
        low=uv.min(0);high=uv.max(0)
        t[:2]+=.85*(np.float32([cx,cy])-.5*(low+high))*t[2]/focal
        size=.5*float((high-low).max())
        t[2]=np.clip((.35+.65*size/fill)*t[2],.57,34.)
    assert t[2]+xyz[:,2].min()>.02
    return r,t,float(focal)
def axes40(r):
    # Direction object→camera, expressed in the nominal reference frame.
    return -np.asarray(r)[...,2]
def evidence40(g,r,t,f,size):
    q=layers35(g,r,t,f,size)
    v=q.ids[0]>0
    current=q.ids[0][v];behind=q.ids[1][v]
    normal=g.norm@np.float32(r);normal[normal[:,2]>0]*=-1.
    n=normal[q.face[0][v]];u=normal[q.face[1][v]]
    material=np.float32(g.palette)/255.
    shade=np.linalg.norm(material[current]-material[behind],axis=1)
    side=(1.-(n*u).sum(1)).clip(0.,1.)
    # If the removed part would expose a surface of similar color and normal,
    # its outline may still help, but its entire area is not evidence.
    benefit=np.where(behind==0,1.,(.20+.59*np.minimum(1.,shade/.48)+.48*side).clip(.0,1.))
    scale=(384./size)**2
    visible=scale*np.bincount(current,minlength=g.count+1)
    distinct=scale*np.bincount(current,weights=benefit,minlength=g.count+1)
    return np.float32(visible),np.float32(distinct)
def table40(g):
    angles=[];size=PROTOCOL40['size']
    for a,b in VIEWS40:
        r,t,f=camera40(g,a,b)
        px,contrast=evidence40(g,r,t,f,size)
        angles.append(dict(rotation=r,shift=t,visible=px,contrast=contrast))
    return {k:np.stack([row[k]for row in angles])for k in angles[0]}
def capacity40(amount,ref):
    return .28*(1.-np.exp(-amount/42.))+.35*(1.-np.exp(-amount/280.))+.37*np.sqrt((amount/ref).clip(0.,1.))
def merits40(bank,ids):
    v=bank['visible'][:,ids];c=bank['contrast'][:,ids]
    score=.70*c+.30*v
    return capacity40(score,score.max(0,keepdims=True).clip(1.))
def choose40(bank,ids,previous=None,old=None):
    # Previous can be a numbered planned angle, or a live observation in the same model frame.
    ids=np.asarray(sorted(set(int(i)for i in ids)))
    assert len(ids)and ids.min()>0 and ids.max()<bank['visible'].shape[1]
    enough=merits40(bank,ids)
    if previous is not None:
        old=(bank['rotation'][previous],bank['visible'][previous],bank['contrast'][previous])
    credit=np.zeros(len(VIEWS40),'f')
    if old is not None:
        r,v,c=old
        base=.70*bank['contrast'][:,ids]+.30*bank['visible'][:,ids]
        before=capacity40(.70*c[ids]+.30*v[ids],base.max(0).clip(1.))
        angles=axes40(bank['rotation'])@axes40(r)
        benefit=np.maximum(0.,enough-before)
        utility=.22*enough+.78*benefit
        # Reject another photograph almost identical to one we already have.
        credit=np.where(angles>.88,-1.,.02*(1.-angles))
    else:utility=enough
    total=utility.mean(1)+credit
    best=int(np.argmax(total))
    if previous is not None:assert best!=previous
    return best
def planstage40(g,grid):
    target=g.added
    first=choose40(grid,target)
    second=choose40(grid,target,first)
    different=choose40(grid,target,0)
    exact={g.rows[j-1]['uid']:choose40(grid,[j])for j in range(1,g.count+1)}
    return dict(first=first,after_first=second,after_standard=different,by_slot=exact)
def angle40(key):
    f=read09(FINAL40)
    assert f['policy']==sha09(POLICY40)
    p=BANK40/(key+'.npz')
    return load30(p,f['stages'][key]['digest'])
def standard40():
    cv2.setNumThreads(1);tic=perf_counter();registry={}
    frozen_file(POLICY40,design40())
    for i,key in enumerate(book37('build')):
        g=model37(key)
        path=BANK40/(key+'.npz');note=path.with_suffix('.json')
        if not note.exists():
            grid=table40(g)
            h=save30(path,grid,S40)
            proposal=planstage40(g,grid)
            frozen_file(note,dict(digest=h,program=sha09(POLICY40),choice=proposal))
        entry=read09(note)
        assert entry['program']==sha09(POLICY40)and entry['digest']==sha09(path)
        registry[key]=entry
        if not i or(i+1)%12==0:print('camera recommendations',i+1,'/',len(book37('build')),int(perf_counter()-tic),'s',flush=True)
    frozen_file(FINAL40,dict(stages=registry,policy=sha09(POLICY40),automatic=False))
    print('all manual views set',len(registry),flush=True)
if __name__=='__main__':standard40()
