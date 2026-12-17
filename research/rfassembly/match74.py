"""Estimate pose-consistent intact RGB neighbors. Local offsets measure disagreement but never erase a suspected gap."""
from reference74 import *
FOLDER=M/'match'
def plan():
    return dict(code=src('reference74','match74'),source=filehash(M/'features.json'),
         retrieval='From the same assembly only, match the RF/DINO foreground to every independent normal photo. Rank by 16-grid bidirectional correspondence with spatial cost, pooled shape and global feature. RANSAC similarity from mutual pairs on top 8. Keep 5 fitted references. No free dense warp. Include original-scale geometric and appearance differences plus feature distances.',
         pixels='64x64 grid, same location for all query and aligned evidence. Preserve missing-part signal via rigid reference even if local matching finds a similar pixel elsewhere.',
         automatic=False)
def coords(side=32):
    return plane28(side).reshape(-1,2)
def normalize(x,dim):
    return F.normalize(x.float(),dim=dim,eps=1.e-5)
@torch.inference_mode()
def shortlist(a,b,qa,qb):
    # Downsample for retrieval; cost covers both absence on the query side and added coverage on the reference side.
    x=normalize(F.avg_pool2d(torch.cat([a,b],0).float(),2),1).flatten(2)
    occ=F.avg_pool2d(torch.cat([qa,qb],0)[:,3:4].float(),4).flatten(1)
    grid=coords(16);d=torch.cdist(grid,grid,p=2)
    corr=torch.einsum('cp,ncq->npq',x[0].half(),x[1:].half()).float()-.42*d
    u=occ[0];v=occ[1:]
    def avg(z,w):return (z*w).sum(-1)/w.sum(-1).clamp(min=1)
    l=avg(corr.amax(-1),u);r=avg(corr.amax(-2),v)
    dot=F.cosine_similarity((x[0]*u).sum(-1)[None],(x[1:]*v[:,None]).sum(-1))
    dice=2*(u*v).sum(-1)/(u.sum(-1)+v.sum(-1)+1.e-3)
    rank=.41*l+.36*r+.17*dot+.06*dice
    return torch.argsort(rank,descending=True,stable=True)[:8]
def fit(p,q,weights):
    unit=np.eye(2,3,dtype='f')
    if len(p)<5:return unit,0.
    # Rows are correspondences from observed (query) to an intact view.
    cv2.setRNGSeed(7428)
    mat,used=cv2.estimateAffinePartial2D(p,q,method=cv2.RANSAC,ransacReprojThreshold=.085,maxIters=400,confidence=.995,refineIters=5)
    if mat is None:return unit,0.
    scale=np.linalg.norm(mat[0,:2])
    if not .66<=scale<=1.54 or abs(mat[0,1])>.64 or np.linalg.norm(mat[:,2])>.49:return unit,0.
    mass=(weights*used[:,0]).sum()
    if mass<4:return unit,0.
    return mat.astype('f'),min(1.,mass/135.)
def align(q,r,x,y):
    grid=coords()
    n=len(r)
    a=normalize(q,1).flatten(2);b=normalize(r,1).flatten(2)
    c=torch.einsum('cp,ncq->npq',a[0].half(),b.half()).float()
    corr=c-.32*torch.cdist(grid,grid,p=2)[None]
    score,near=corr.max(2)
    back=corr.argmax(1).gather(1,near)==torch.arange(1024,device='cuda')[None]
    u=F.avg_pool2d(x[:,3:4],2).flatten(1)
    v=F.avg_pool2d(y[:,3:4],2).flatten(1)
    valid=(u>.42)&(v.gather(1,near)>.42)&back&(score>.13)
    pt=grid.cpu().numpy();indexes=near.cpu().numpy();ok=valid.cpu().numpy();w=score.cpu().numpy()
    fits=[fit(pt[m],pt[indexes[j,m]],w[j,m])for j,m in enumerate(ok)]
    mat=torch.as_tensor(np.stack([a for a,b in fits]),device='cuda')
    mass=torch.as_tensor([b for a,b in fits],device='cuda',dtype=torch.float32)
    glob=F.affine_grid(mat,(n,1,32,32),align_corners=False)
    warp=F.affine_grid(mat,(n,1,64,64),align_corners=False)
    ref=grid28(y,warp)
    foreground=x[:,3]+ref[:,3]
    area=foreground.sum((1,2)).clip(min=1)
    overlap=2*(x[:,3]*ref[:,3]).sum((1,2))/area
    delta=torch.abs(x[:,:3]-ref[:,:3]).mean(1)
    photo=(foreground*delta).sum((1,2))/area
    match=F.cosine_similarity(grid28(r.float(),glob),q.float(),dim=1)
    sim=(F.avg_pool2d(foreground,2)*match).sum((1,2))*4./area
    reliability=.54*sim+.39*overlap+.07*mass-.34*photo
    dist=torch.cdist(glob.reshape(n,-1,2),grid[None].expand(n,-1,2))
    local=(c-.72*dist).amax(2).view(n,32,32)
    back=(c-.72*dist).amax(1).view(n,1,32,32)
    reverse=grid28(back,glob)[:,0]
    field=[match,local,reverse]
    for lo,hi in [(0,256),(256,640),(640,1024)]:
        field.append(F.cosine_similarity(grid28(r[:,lo:hi].float(),glob),q[:,lo:hi].float(),dim=1))
    field=F.interpolate(torch.stack(field,1),(64,64),mode='bilinear',align_corners=False)
    # Measure support for a normal brick surviving at this exact projected location.
    normal=torch.sum(x[:,8:11]*ref[:,8:11],1)
    color=(x[:,:3]-ref[:,:3])
    rgb=ref[:,:3];sample=x[:,:3]
    def chroma(im):return (im-im.mean(1,True))/(.15+im.mean(1,True))
    chrom=(chroma(rgb)-chroma(sample)).abs().mean(1)
    def spread(image):
        v=image.mean(1,True)
        return (F.max_pool2d(v,5,1,2)+F.max_pool2d(-v,5,1,2))[:,0]
    diff=torch.stack([delta,color.mean(1),chrom,normal,ref[:,3]-x[:,3],ref[:,4]-x[:,4],
            spread(rgb),spread(sample).expand(n,-1,-1),reliability[:,None,None].expand(-1,64,64)],1)
    value=torch.cat([x[:,3:8].expand(n,-1,-1,-1),ref[:,3:8],field,diff],1)
    assert value.shape==(8,25,64,64)
    return value,reliability
@torch.inference_mode()
def pairs(z,local,i,bank):
    ids=shortlist(z[i:i+1],z[:bank],local[i:i+1],local[:bank])
    feat,score=align(z[i:i+1],z[ids],local[i:i+1],local[ids])
    order=torch.argsort(score,descending=True,stable=True)[:5]
    return feat[order].half().cpu().numpy(),ids[order].cpu().numpy(),score[order].cpu().numpy()
def collect():
    initialize37()
    assert rd(M/'policy.json')==config74()
    policy=plan();save(FOLDER/'policy.json',policy)
    records={};t=time.perf_counter()
    for name,g in inputs74().items():
        f=FOLDER/(name+'.npz');srcfile=M/'codes'/(name+'.npz')
        assert filehash(srcfile)==rd(M/'features.json')['files'][name]
        if not f.exists():
            with np.load(srcfile)as d:
                z=torch.as_tensor(d['deep'],device='cuda')
                v=torch.as_tensor(d['local'],device='cuda',dtype=torch.float32)
                pos=d['affine'][len(g['bank']):]
            n=len(g['bank'])
            rows=[pairs(z,v,i,n) for i in range(n,len(z))]
            merged=[np.stack(a)for a in zip(*rows)]
            assert all(np.isfinite(a).all()for a in merged)
            archive(f,pair=merged[0],order=merged[1],score=merged[2],transform=pos)
            del z,v,merged,rows
        records[name]=filehash(f)
        print(name,len(g['queries']),round(time.perf_counter()-t),'s',flush=True)
    save(FOLDER/'verified.json',dict(config=filehash(FOLDER/'policy.json'),files=records))
if __name__=='__main__':collect()
