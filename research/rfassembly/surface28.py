"""Dense pixel supervision for aligning an intact reference. Use only original cameras in the training and development splits."""
from paired26 import *
S28=P/'v28'
FACES28=S28/'surfaces'
META28=FACES28/'source.json'
SEED28=280971
SIDE28=384
POLICY28=dict(side=SIDE28,fields=['RGB','visible surface','foreground before extra cover','local normal x y toward viewer','absolute silhouette + internal dihedrals'],
    normal='Horizontal right, vertical down, positive depth toward viewer. Flip orientation to make the Z hemisphere consistent across triangle windings. Discontinuities and unoriented thin edges are approximate. Invalid target = 0,0,0.',
    generated='Only v25 training and development OMR. Color, roll, distance and camera angle are randomized. Real cameras are training-only targets. Source projection never supplied to the model at inference.',
    invariants='Synthetic silhouette before card, after card and face owners independently checked. Never treat the natural absence of an expected part as artificial cover. No training with physical errors here. No held-out photo labels used.')
def settings28():
    return dict(sources={z:dict(mobile=sha09(MAP24/(z+'.json')),omr=sha09(CAD25/(z+'.json')))for z in ['train','dev']},
        geometry=codes24('surface28 paired26 atlas24 views24 render25 look23'),labels=POLICY28)
def norms28(points,tri):
    u=points[tri]
    normals=np.cross(u[:,1]-u[:,0],u[:,2]-u[:,0]).astype('f')
    length=np.linalg.norm(normals,axis=1,keepdims=True)
    return normals/length.clip(min=1.e-8)
def edge28(n,valid,ids):
    # Use the same geometry-based target, never photo gradients as labels.
    def segment(dx,dy):
        v=(np.roll(valid,(dy,dx),(0,1))!=valid)
        other=np.roll(n,(dy,dx),(0,1))
        flip=np.sum(n*other,axis=2)<.77
        if ids is not None:
            before=np.roll(ids,(dy,dx),(0,1))
            flip|=(before!=ids)&(before>0)&(ids>0)
        return v|(valid&flip)
    edge=segment(1,0)|segment(0,1)
    return (edge*255).astype('u1')
def squash28(a,mode):
    h,w=a.shape[:2]
    assert h<=w and w in (768,576)and 3*h>=2*w
    p=cv2.resize(a,(SIDE28,int(round(SIDE28*h/w))),interpolation=mode)
    pad=(SIDE28-p.shape[0])//2
    if not pad:return p
    return cv2.copyMakeBorder(p,pad,pad,0,0,cv2.BORDER_CONSTANT,value=0)
def target28(photo,visible,subject,normals,known,owners=None):
    assert visible.shape==subject.shape==known.shape==normals.shape[:2]
    assert visible.sum()>0 and not np.any(visible&~subject)
    normals=np.where(known[...,None],normals,0.)
    normals[normals[:,:,2]<0]*=-1
    sharp=edge28(normals,known,owners)
    enc=np.clip((normals+1.)*126.+1.,1.,253.).round().astype('u1')
    enc[~known]=0
    rgb=squash28(photo,cv2.INTER_AREA)
    key=squash28(enc,cv2.INTER_NEAREST_EXACT)
    soft=squash28(np.stack([visible*255,subject*255,sharp],-1).astype('u1'),cv2.INTER_AREA)
    result=np.dstack((rgb,soft[:,:,:2],key,soft[:,:,2]))
    assert result.shape==(384,384,9)and result.dtype==np.uint8
    return result
def mobile28(z,n,g,q,nt):
    assert z in ('train','dev')
    image=read24(z,n,q,'rgb');all_fg=read24(z,n,q,'fg')>0;owners=read24(z,n,q,'id')
    e,K=poses24(n,q['key'])
    tri=projection24(g,e,K)
    visible=tri>=0
    iou=(visible&all_fg).sum()/max(1,(visible|all_fg).sum())
    assert abs(iou-q['calibration_iou'])<.000001
    normals=(nt@e[:3,:3].astype('f'))*np.float32([1,1,-1])
    return target28(image,all_fg,all_fg,normals[tri],visible&all_fg,owners)
def virtual28(z,record,i,j,g,nt):
    assert z in ('train','dev')
    image,visible=readcad25(z,record,i,j)
    proj=assembly_angle26(g,record)
    # assembly_angle26 incorporates the principal-point jitter into offset for part projections.
    # The cached whole-mesh pixel coordinates are separate and must receive it once as in cam25.
    proj.p+=np.float32(record['shift'])
    tag=np.arange(1,len(g.tri)+1)
    c=np.column_stack((tag%256,tag//256%256,tag//65536)).astype('u1')
    raster=worker23().render(proj.size,proj.p[g.tri],proj.z[g.tri],c,0)
    idx=raster.astype('i')@np.int32([1,256,65536])-1
    occ=np.where(idx>=0,g.owner[idx],0)
    assert np.array_equal(np.bincount(occ.ravel(),minlength=len(g.rgb))[1:],record['extent'])
    assert np.array_equal(occ[visible>0],visible[visible>0])
    normals=nt@proj.basis.T
    return target28(image,visible>0,idx>=0,normals[idx],visible>0,visible)
def cases28(z):
    assert z in ('train','dev')
    for n,v in full24(z).items():
        def produce(n=n,v=v):
            x,t,c=scan(n);g=NS(n=n,x=x,t=t);nt=norms28(x,t)
            for shot in v['views']:yield mobile28(z,n,g,shot,nt)
        yield 'camera-'+n,len(v['views']),produce
    groups=defaultdict(list)
    for record,pose,i,j in cad25(z):groups[i].append((pose,j))
    src=reserve25()[z]
    for i,items in groups.items():
        def produce(i=i,items=items):
            g=cook23(src[i]['part']);nt=norms28(g.xyz,g.tri)
            for pose,j in items:yield virtual28(z,pose,i,j,g,nt)
        yield f'cad-{i:03}',len(items),produce
def count28(a):
    return dict(n=int(len(a)),vis=int((a[:,:,:,3]>127).sum()),both=int((a[:,:,:,4]>127).sum()),
        normal=int((a[:,:,:,5]>0).sum()),edge=int((a[:,:,:,8]>64).sum()))
def make28(z):
    frozen_file(META28,settings28())
    start=perf_counter();items={};stats=defaultdict(Counter)
    for j,(key,size,make)in enumerate(cases28(z),1):
        path=FACES28/z/(key+'.npy');meta=path.with_suffix('.json')
        if not meta.exists():
            a=np.stack(list(make()))
            assert len(a)==size
            s=count28(a)
            assert 0<s['vis']<=s['both']and s['normal']>.88*s['vis']
            path.parent.mkdir(exist_ok=True,parents=True)
            if not path.exists():
                with path.open('xb')as f:np.save(f,a,allow_pickle=False)
            else:assert np.array_equal(a,np.load(path,allow_pickle=False))
            frozen_file(meta,dict(config=sha09(META28),region=z,source=key,stats=s,hash=sha09(path)))
        q=read09(meta)
        assert q['config']==sha09(META28) and q['region']==z and q['stats']['n']==size and q['hash']==sha09(path)
        items[key]=sha09(meta);stats[key.split('-')[0]].update(q['stats'])
        if j%24==0:print(z,j,sum(v['n']for v in stats.values()),'targets',int(perf_counter()-start),'s',flush=True)
    check={k:dict(v)for k,v in stats.items()}
    frozen_file(FACES28/(z+'.json'),dict(config=sha09(META28),items=items,statistics=check))
    print(z,check,int(perf_counter()-start),'s',flush=True)
def open28(z):
    assert z in ('dev','train')and settings28()==read09(META28)
    q=read09(FACES28/(z+'.json'))
    assert q['config']==sha09(META28)
    total=q['statistics']
    buffers={k:np.empty((v['n'],384,384,9),dtype='u1')for k,v in total.items()}
    off=Counter()
    for k,d in q['items'].items():
        path=FACES28/z/(k+'.npy');meta=path.with_suffix('.json')
        assert d==sha09(meta)
        note=read09(meta);assert note['hash']==sha09(path)
        mat=np.load(path,allow_pickle=False)
        assert mat.shape==(note['stats']['n'],384,384,9)and mat.dtype==np.uint8
        c=k.split('-')[0]
        buffers[c][off[c]:off[c]+len(mat)]=mat
        off[c]+=len(mat)
    assert all(off[k]==len(x)for k,x in buffers.items())
    return buffers
if __name__=='__main__':
    cv2.setNumThreads(1)
    for z in sys.argv[1:]:make28(z)
