"""Make an unknown-edit inspection set. Every request gives the unmodified CAD for the full target, never the changed version."""
from scopebank11 import *
import generate as gr
from render10 import card,backgrounds,intervention,independent
SCENARIOS=[k for k,n in PLAN_FULL['per_object'].items()for _ in range(n)]
MAXS=32
CATEGORIES=['uncertain','supported','missing','color','shift','substitute']
def handed11(shape):
    # The old renderer maps camera depth toward the viewer while Y increases downward.
    # Reflect X at import so the RGB projection matches conventional real camera handedness.
    parts,center,diag,fp=shape
    flip=np.float32([-1,1,1])
    return [(i,k,d,v*flip,t,c)for i,k,d,v,t,c in parts],center*flip,diag,fp
def unit_mesh(shape):
    parts,center,diag,fp=shape
    xyz=np.concatenate([(v[t]-center)/diag for i,k,d,v,t,c in parts])
    ids=np.concatenate([np.full(len(t),i,'u1')for i,k,d,v,t,c in parts])
    palette=np.float32([[0,0,0]]+[p[5]for p in parts])
    return xyz,ids,palette,center,diag
def pick_new(row,rng):
    v,t=local(row['design'])
    s=np.ptp(v,0)
    choices=['3001','3002','3003','3004','3005','3020','3021','3022','3023b','3024',
             '3710','3623','2431','3069b','3068b','3070b','4070','98138','6141','15535','87580','54200','3040b','4589']
    options=[]
    for q in choices:
        d=q+'.dat'
        if d==row['design']:continue
        w,faces=local(d)
        ext=np.ptp(w,0)
        if np.array_equal(ext,s)and len(faces)==len(t):continue
        err=np.linalg.norm(np.log((4+ext)/(4+s)))
        options.append((err,d))
    return sorted(options)[int(rng.integers(0,4))][1]
def lighting(v,ids,beam):
    norm=np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0])
    norm/=np.linalg.norm(norm,axis=1,keepdims=True).clip(min=1e-10)
    norm[norm[:,2]<0]*=-1.
    b=norm@beam
    return np.stack([ids,(153+b*96).clip(48,250),(205*b.clip(min=0)**16).clip(0,236)],1).astype('u1')
def raw_views11(rng,rows,mesh,goals,typ):
    xyz,ids,palette,center,diag=mesh
    for attempt in range(5):
        a,e,r=np.deg2rad([rng.uniform(-180,180),rng.uniform(5,79),rng.uniform(-23,23)])
        m=np.float32([[np.cos(a),0,-np.sin(a)],[-np.sin(a)*np.sin(e),-np.cos(e),-np.cos(a)*np.sin(e)],[-np.sin(a)*np.cos(e),np.sin(e),-np.cos(a)*np.cos(e)]])
        m[:2]=np.float32([[np.cos(r),-np.sin(r)],[np.sin(r),np.cos(r)]])@m[:2]
        beam=np.float32([rng.uniform(-.72,.31),rng.uniform(-.81,-.27),rng.uniform(.42,.84)])
        dist=rng.uniform(2.1,3.9)
        def view(pts):
            v=pts@m.T
            z=1./(dist-v[:,:,2]);return v,z,v[:,:,:2]*z[:,:,None]
        v,z,q=view(xyz)
        lo=q.min((0,1));hi=q.max((0,1));scale=rng.uniform(.53,.92)*384/np.max(hi-lo)
        origin=np.float32(384*(.5+rng.uniform(-.054,.054,2))-.5*(hi+lo)*scale)
        def projection(vertices,zcoord,uv,index):
            return gr.depth.render(384,uv*scale+origin,zcoord,lighting(vertices,index,beam),0)
        whole=projection(v,z,q,ids)
        if min(int((whole[:,:,0]==n).sum())for n in goals)>=160:break
    first=goals[0];chosen=~np.isin(ids,goals)
    other=xyz[chosen]
    tag=ids[chosen]
    colors=palette.copy();edits={}
    if typ=='color':
        c=np.float32([[35,96,185],[224,39,28],[245,181,11],[8,149,66],[24,23,27],[236,237,241],[128,43,166]])
        colors[first]=c[rng.choice(np.flatnonzero(np.linalg.norm(c-colors[first],axis=1)>125))]
        changed=whole
    else:
        if typ=='shift':
            add=xyz[ids==first]+np.float32(rng.choice([[1,0,0],[-1,0,0],[0,0,-1],[0,0,1]]))*.008/diag
        if typ=='substitute':
            original=rows[first-1]
            alternative=pick_new(original,rng)
            edits['other_design']=alternative
            w,t,c=part_xyz(dict(original,design=alternative))
            add=(w[t]*np.float32([-1,1,1])-center)/diag
        if typ in ('shift','substitute'):
            tag=np.concatenate([tag,np.full(len(add),first,'u1')])
            other=np.concatenate([other,add])
        changed=projection(*view(other),tag)
    if typ=='missing':
        assert np.array_equal(whole[:,:,0]!=changed[:,:,0],np.isin(whole[:,:,0],goals))
    return whole,changed,colors,edits
def camera_pair(rows,added,mesh,split,i,j):
    seed=PLAN_FULL['seed']+{'train':1000000,'dev':2000000,'test':3000000,'lab':4000000}[split]+i*215+j
    rng=np.random.default_rng(seed)
    mode=SCENARIOS[j]
    previous=[x for x in range(1,len(rows)+1)if x not in added]
    assert added and previous
    if mode.startswith('new'):goals=[int(rng.choice(added))]
    elif mode.startswith('past'):goals=[int(rng.choice(previous))]
    elif mode=='double':goals=[int(rng.choice(added)),int(rng.choice(previous))]
    else:goals=[int(rng.integers(1,len(rows)+1))]
    kind=mode if mode in ('shift','substitute','color')else 'missing'
    original,changed,colors,edits=raw_views11(rng,rows,mesh,goals,kind)
    base=original[:,:,0]
    original_counts=np.bincount(base.ravel(),minlength=MAXS+1)
    if j%3==1:
        b=backgrounds(split if split!='lab'else 'test')
        ground=cv2.resize(b[int(rng.integers(len(b)))].astype('f'),(384,384),interpolation=3)
    else:ground=cv2.resize(rng.normal(0,17,(6,7,3)).astype('f'),(384,384))+rng.uniform(48,221,(1,1,3))
    hue=rng.uniform(.8,1.23,3).astype('f')
    noise=rng.normal(0,rng.uniform(1.,6.),(384,384,3)).astype('f')
    a=card(original,mesh[2],noise,ground,hue);b=card(changed,colors,noise,ground,hue)
    target=np.uint8(base==goals[0])
    if mode=='random_crop':
        (a,b),_,_,_=independent([a,b],target,'crop',seed+6021)
        _,base,_,_=independent([original],base,'crop',seed+6021)
        # independent() binarizes masks. Recover the exact owner for every slot by a bit-plane replay.
        base=np.zeros_like(target)
        for bit in range(6):
            _,u,_,_=independent([original],(original[:,:,0]>>bit)&1,'crop',seed+6021)
            base|=u<<bit
    elif (mode.endswith('_partial')or mode=='hidden')and target.any():
        (a,b),_,oc,_=intervention([a,b],target,'hidden'if mode=='hidden'else 'partial',seed+11022)
        base=np.where(oc>0,0,base)
    if mode=='hidden':assert np.array_equal(a,b)
    gamma=rng.uniform(.79,1.31)
    lut=np.round(255*(np.arange(256)/255)**gamma).astype('u1')
    blur=rng.uniform(.15,1.18)
    a,b=[cv2.GaussianBlur(cv2.LUT(p,lut),(5,5),blur)for p in (a,b)]
    counts=np.bincount(base.ravel(),minlength=MAXS+1)
    src=np.abs(a.astype('i2')-b).max(2)
    masks=[];visible=[];different=[]
    for goal in goals:
        area=base==goal
        visible.append(int(area.sum()))
        different.append(int((area&(src>3)).sum()))
        masks.append(np.packbits(area,axis=1))
    if len(masks)==1:masks.append(np.zeros_like(masks[0]))
    lab=dict(mode=mode,kind=kind,targets=goals,visible=visible,changed_pixels=different,equal=not bool(src.any()),
        surface=counts[1:].tolist(),original=original_counts[goals].tolist(),**edits)
    return [a,b],lab,np.stack(masks)
def frames11(record,split,index,geo=None):
    rows=record['part']
    if geo is None:geo=handed11(mesh_of(rows,record['geometry']))
    mesh=unit_mesh(geo)
    photos=[];lab=[];masks=[]
    for j in range(len(SCENARIOS)):
        pair,truth,area=camera_pair(rows,record['add'],mesh,split,index,j)
        photos.extend(pair);lab.append(truth);masks.append(area)
    return photos,lab,np.stack(masks)
if __name__=='__main__':
    cv2.setNumThreads(1)
    for k in (0,3,8):
        item=scope_catalog()['train'][k]
        p,m,t=frames11(item,'train',k)
        print(k,len(p),t.shape,Counter(r['mode']for r in m if not r['equal']))
