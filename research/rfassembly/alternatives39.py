"""Generate explicit counterexamples in the shared frame of the registered reference.
A structural test, not a physics engine. Only visible image evidence can earn detection credit.
"""
from reserve39 import *
from contacts23 import geoms23,edge23,Y23
ALT39=S39/'moves'
MOVE39=ALT39/'method.json'
POSSIBLE39=dict(seed=3901742,radius=20.,turns=[90,-90,180],limit=3,attempts=45,
     plan='Find parts supported by a registered stud with a vertical antistud. Keep source contact and destination contact. No known attached part on its top. Translate one stud, rotate around the footprint or a support, or replace the geometry while retaining color. Check overlap before permitting a proposed edit.',
     validation='Require the old and new part to have at least one recognized connection. All editing occurs on the proposed part alone. Reject transverse mesh crossings at tolerance 0.16 LDU. Catalogue or mesh limitations still admit floating components, non-stud connections and unverified real-world fit. No licensed proprietary manual screenshots.')
# Standard parts with examples of a plate / brick / tile, a slope, or a round profile.
# Nominate a change in geometry. Derive size and actual attachment from the part geometry, not these labels.
SUBSTITUTE39=['3024','3070b','3005','6141','3062b','54200','35338','3023','3069b','3004','2412b','3794b','3040b',
       '3623','3622','63864','3710','2431','3010','3666','6636','3009','3022','3003','3068b','15068','3021','3002',
       '3020','3001','87079','3795','2456','3034','3031','2420','2357','27263','33909','35480','11477','15395']
def editplan39():
    assert read09(RANK39)['book']==reservation39()
    return dict(source=sha09(RANK39),recipe=POSSIBLE39,proposals=SUBSTITUTE39,codes=codes24('alternatives39 reserve39 contacts23 layout23'))
def normal39(q):return float(q[1])>.999
@lru_cache(None)
def shape39(design):
    v,t=raw23(design)
    a,b=v.min(0),v.max(0)
    pts=connectors39(design)
    down=np.array([p for s,c,p,d in pts if s=='hole'and c=='hole'and normal39(d)],'d').reshape(-1,3)
    size=np.ptp(v,axis=0)
    return a,b,down,(a+b)*.5,size,len(t)
@lru_cache(1)
def exchange39():
    choices=[]
    for stem in SUBSTITUTE39:
        d=stem+'.dat'
        try:a,b,down,_,shape,_=shape39(d)
        except (KeyError,IndexError,AssertionError,ValueError,UnicodeError):continue
        if len(down):choices.append((d,shape,down))
    return choices
def simple_row39(entry,a,x,design=None):
    return dict(design=design or entry['design'],color=entry['color'],center=np.round(x,4).tolist(),rot=np.round(a,6).reshape(-1).tolist())
def try39(rng,row,kind,anchor):
    a,x=placement39(row)
    lo,hi,down,box,size,_=shape39(row['design'])
    if not len(down):return
    body=a.T@(anchor-x)
    if np.min(np.linalg.norm(down-body,axis=1))>.04:return
    if kind=='shift':
        for off in rng.permutation(np.float64([[1.,0.,0.],[0.,0.,1.],[-1.,0.,0.],[0.,0.,-1.]])):
            yield simple_row39(row,a,x+a@(off*20.))
    elif kind=='rotate':
        mid=np.rint(box/10.)*10.
        axes=[(k,mid)for k in rng.permutation(POSSIBLE39['turns'])]
        axes.extend((k,body)for k in rng.permutation(POSSIBLE39['turns']))
        for turn,center in axes:
            rot=Y23(int(turn))
            yield simple_row39(row,a@rot,x+a@(center-rot@center))
    else:
        assert kind=='replace'
        variants=[]
        for name,extent,points in exchange39():
            if name==row['design']:continue
            # Prefer a similar footprint with a changed silhouette, surface detail or height.
            for angle in [0,90]:
                ro=Y23(angle)
                scale=np.abs(ro)@extent
                closeness=np.abs(np.log((size+2.)/(scale+2.)))
                gap=closeness[0]+closeness[2]+.17*closeness[1]
                if gap>1.35:continue
                arm=points@ro.T
                shift=body[None]-arm
                orig=(np.ptp(down,axis=0)*.5+down.min(0))
                objective=np.linalg.norm(shift+arm.mean(0)-orig,axis=1)
                q=int(np.argmin(objective))
                variants.append((float(gap+rng.uniform(-.2,.26)+.01*objective[q]),simple_row39(row,a@ro,x+a@shift[q],name)))
        variants.sort(key=lambda p:p[0])
        for _,thing in variants[:7]:yield thing
def snapshot39(rows):
    segments=geoms23(rows)
    return segments,np.stack([q.low for q in segments]),np.stack([q.high for q in segments])
def place_ok39(thing,j,frame):
    body,l,h=frame
    shape=geoms23([thing])[0]
    overlap=np.minimum(shape.high,h)-np.maximum(shape.low,l)
    mask=np.where((overlap>.16).all(-1))[0]
    for i in mask:
        if i==j-1:continue
        target=body[i]
        # Quick rejection of very large non-coplanar intersections before precise edge tests.
        if np.min(overlap[i])>6.1 and np.prod(overlap[i])>1700:return False
        if edge23(shape,target)[0]or edge23(target,shape)[0]:return False
    return True
def transforms39(row,seed):
    parts=row['part']
    matches=bonds39(parts)
    engaged={q[0]for q in matches}
    supports=defaultdict(list)
    available={}
    for i,part in enumerate(parts,1):
        for sex,cat,p,d in pins39(part):
            if sex=='stud'and cat=='stud':available[tuple(np.round(p,3))]=i,d
    for a,b,point,t,w in matches:
        if t!='stud'or w!='hole'or b in engaged:continue
        if len(raw23(parts[b-1]['design'])[1])>2800:continue
        supports[b].append(point)
    if not supports:return dict(shift=[],rotate=[],replace=[])
    snapshot=snapshot39(parts)
    rng=np.random.default_rng(seed)
    accepted={};seen=set()
    for mode in ['shift','rotate','replace']:
        output=[];attempt=0
        for j in rng.permutation(list(supports)).tolist():
            part=parts[j-1]
            if len(output)>=POSSIBLE39['limit']or attempt>=POSSIBLE39['attempts']:break
            base=supports[j][rng.integers(len(supports[j]))]
            for alternative in try39(rng,part,mode,np.float64(base)):
                stamp=(j,key_part(alternative))
                if stamp in seen:continue
                seen.add(stamp)
                if key_part(part)==key_part(alternative):continue
                agreement=[]
                for sex,cat,point,axis in pins39(alternative):
                    if sex!='hole'or cat!='hole':continue
                    other=available.get(tuple(np.round(point,3)))
                    if other and other[0]!=j and axis@other[1]>.999:agreement.append(other[0])
                if not agreement:continue
                attempt+=1
                if not place_ok39(alternative,j,snapshot):continue
                if mode=='rotate'and near_invariant39(part,alternative):continue
                output.append(dict(slot=j,after=alternative,contacts=len(agreement)))
                break
        accepted[mode]=output
    return accepted
def near_invariant39(a,b):
    # Drop rotations of symmetrical bricks that leave the geometry identical, irrespective of texture or label.
    v,_=raw23(a['design'])
    def footprint(r):
        rot,p=placement39(r)
        samples=v@rot.T+p
        return {tuple(point)for point in np.rint(samples*2.).astype('i')}
    x=footprint(a);y=footprint(b)
    return len(x&y)>.92*max(len(x),len(y))
def alternatives39(z,done=None):
    assert z in ['train','dev','test']
    frozen_file(MOVE39,editplan39())
    rows=choices39()[z]
    tic=perf_counter();registry={};counts=Counter()
    for i,row in enumerate(rows):
        if done is not None and i>=done:break
        path=ALT39/z/('%04d.json'%i)
        if not path.is_file():
            seed=POSSIBLE39['seed']+int(row['geometry'][:8],16)
            items=transforms39(row,seed)
            frozen_file(path,dict(geometry=row['geometry'],rule=sha09(MOVE39),cases=items))
        entry=read09(path)
        assert entry['geometry']==row['geometry']and entry['rule']==sha09(MOVE39)
        for k,changes in entry['cases'].items():
            counts[k]+=len(changes);counts[k+'_models']+=int(bool(changes))
        registry[str(i)]=sha09(path)
        if not i or(i+1)%36==0:print(z,i+1,len(rows),dict(counts),int(perf_counter()-tic),'s',flush=True)
    if len(registry)==len(rows):
        frozen_file(ALT39/(z+'.json'),dict(recipe=sha09(MOVE39),counts=dict(counts),records=registry))
    print(z,len(registry),dict(counts),int(perf_counter()-tic),'s',flush=True)
def readmoves39(z,i):
    f=ALT39/z/('%04d.json'%i)
    table=read09(ALT39/(z+'.json'))
    assert table['records'][str(i)]==sha09(f)and table['recipe']==sha09(MOVE39)
    return read09(f)['cases']
if __name__=='__main__':
    for x in sys.argv[1:]:
        arg=x.split(':');alternatives39(arg[0],None if len(arg)<2 else int(arg[1]))
