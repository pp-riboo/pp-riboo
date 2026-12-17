"""Pose initialization from a full rotation bank. No preset 'up' and no nearest-looking test image."""
from geometry29 import *
ROUGH29=dict(directions=388,rolls=18,width=32,extent=1.29,n=14500,initial_distance=2.1,keep=16,separation=24.,normal=.58,edge=.09)
def fields29(z):
    # Corrections to rough point silhouettes are confined to small gaps, not learned edits to the image.
    mask=z[:,0:1]
    n=z[:,1:4];depth=z[:,4:5]
    def change(v):
        return F.max_pool2d(v,3,1,1)+F.max_pool2d(-v,3,1,1)
    hard=change(mask)
    edge=torch.maximum(hard,(change(depth)*16.).clip(0.,1.))
    seam=(change(n).square().sum(1,keepdim=True)*.73).clip(0.,1.)
    edge=torch.maximum(edge,seam)*mask
    return mask,n,edge
def coarse_grid29(sampler,config=ROUGH29):
    angles=rotations29(config['directions'],config['rolls'])
    width=config['width'];off=config['initial_distance'];length=config['extent']
    a=[];b=[];c=[];d=[]
    for r in angles.split(72):
        shift=f29([0.,0.,off]).expand(len(r),3)
        uv,h=project29(sampler.hull,r,shift)
        box=square29(uv);box[:,2]*=length
        z=zbuffer29(sampler,r,shift,box,width,config['n'])
        m,n,e=fields29(z)
        a.append(m.flatten(1).half())
        b.append(n.flatten(1).half())
        c.append(e.flatten(1).half())
        d.append(box)
    return NS(mask=torch.cat(a),normal=torch.cat(b),edge=torch.cat(c),initial=torch.cat(d),rotation=angles,
            config=config,source=sampler)
def obs29(arr):
    # Lower the weight of the estimated present foreground in marked cover. Avoid deriving a defect from it.
    v,amodal,cover,line,reliable=arr[:,:5].split(1,1)
    current=(.62*v+.38*amodal)*(1.-.14*cover)
    context=(.58+.42*reliable)*v*(1.-cover)
    vnorm=arr[:,5:8]
    return NS(mask=current,coverage=cover,edge=line,visible=v,quality=context,norm=vnorm)
def damp29(b):
    return torch.cat([b[:,:2],b[:,2:].clip(.034,1.15)],1)
def motions29():
    return f29([[x,y,r]for x in (-.12,0.,.12)for y in (-.12,0.,.12) for r in (.85,1.,1.16)])
def local_norm29(norm,rot):
    sign=norm.new_tensor([1.,1.,-1.])
    n=norm.flatten(2).transpose(1,2)
    turned=((n*sign)@rot.transpose(-2,-1))*sign
    return turned.transpose(1,2).reshape(norm.shape)
def cover29(bank,current,moves):
    # Perspective-aware in-plane centering for off-axis subjects.
    field,box=current;box=damp29(box)
    conf=bank.config;s=conf['width']
    ctr=box[:,None,:2]+box[:,None,2:]*moves[None,:,:2]
    rad=box[:,None,2:]*moves[None,:,2:]
    lens=rad*conf['extent']
    vec=torch.cat([ctr,rad],2)
    grid=ctr[:,:,None,None]+plane28(s)[None,None]*lens[:,:,None,None]
    observation=grid28(field,grid.flatten(1,2)).view(len(field),field.shape[1],len(moves),s,s).transpose(1,2).reshape(-1,field.shape[1],s,s)
    m=obs29(observation);t=obs29(field)
    local=local_norm29(m.norm,tilt29(ctr.reshape(-1,2)))
    def dot(x,bank):
        return (x.flatten(1).half()@bank.T).float()
    area=t.mask.sum((1,2,3))[:,None]*(s/field.shape[-1])**2/lens[:,:,0].square()
    hit=dot(m.mask,bank.mask)
    mass=bank.mask.float().sum(1)[None]
    discounts=dot(m.coverage,bank.mask)
    agree=(2.*hit)/(area.reshape(-1,1)+mass-.28*discounts+.001)
    observed=dot(local*m.quality,bank.normal)
    weight=dot(m.quality,bank.mask)
    orientation=(observed-.64*weight)/(hit+.13*mass+4.)
    # Edges are optional evidence. Do not favor geometrically complex views for having more edges.
    details=dot(m.edge,bank.edge)
    contour=(details-.36*dot(m.mask,bank.edge))/(hit+6.)
    gappen=.011*moves[None,:,2].log().abs()+.024*moves[None,:,:2].norm(dim=2)
    allscore=(agree+conf['normal']*orientation+conf['edge']*contour).view(len(box),len(moves),-1)-gappen[:,:,None]
    score,pos=allscore.max(1)
    return score,pos,vec
def diverse29(score,angles,limit=16,separation=24.):
    # Suppress neighboring orientations in SO(3), not nearby image boxes. Keep 180-degree ambiguities for refinement.
    rays=angles.reshape(len(angles),9).T.contiguous()
    threshold=2.*math.cos(math.radians(separation))+1.
    values=score.clone();used=[]
    for i in range(limit):
        top=values.argmax(1)
        dot=rays[:,top].T@rays
        values.masked_fill_(dot>threshold,-999.)
        used.append(top)
    return torch.stack(used,1)
def coarse29(bank,field,box,focal=FOCAL29):
    config=bank.config
    score,move,candidate=cover29(bank,(field,box),motions29())
    top=diverse29(score,bank.rotation,config['keep'],config['separation'])
    indices=move.gather(1,top)
    boxes=candidate.gather(1,indices[:,:,None].expand(-1,-1,3))
    rays=tilt29(boxes[:,:,:2],focal)
    rotation=bank.rotation[top]@rays
    shift=translation29(bank.source.hull,rotation,boxes,focal)
    return NS(rot=rotation,t=shift,score=score.gather(1,top),box=boxes)
def tensors29(z):
    return {k:v.detach().cpu().numpy()for k,v in vars(z).items()if torch.is_tensor(v)}
def sepang29(q,r):
    dot=(q*r).sum((-1,-2))
    return torch.rad2deg(torch.arccos(((dot-1.)*.5).clip(-1.,1.)))
def geometry_probe29():
    # White-box projection test, unconnected to camera performance. Arbitrary off-axis geometry and perfect fields.
    seed25(SEED29)
    g=world29('0023');m=samples29(g)
    R=f29(Rotation.random(18,random_state=SEED29).as_matrix())
    b=f29(np.random.default_rng(SEED29).uniform([-.3,-.25,.16],[.3,.25,.5],(len(R),3)))
    t=translation29(m.hull,R,b)
    mats=[]
    for r,v in zip(R.cpu().numpy(),t.cpu().numpy()):
        a=exact29(g,r,v,192)
        zero=np.zeros_like(a.mask)
        mats.append(np.dstack([a.mask,a.mask,zero,zero,a.mask,a.normal]))
    field=f29(np.stack(mats)).permute(0,3,1,2)
    box,found=search28(field)
    assert torch.all(found)
    torch.cuda.synchronize();tic=perf_counter()
    bank=coarse_grid29(m)
    torch.cuda.synchronize();a=perf_counter()
    out=coarse29(bank,field,box)
    value=sepang29(out.rot,R[:,None]).cpu().numpy()
    print('perfect fields',len(R),'grid',round(a-tic,3),'match seconds',round(perf_counter()-a,3),'max MB',torch.cuda.max_memory_allocated()>>20)
    print('before local solve first',np.round(value[:,0],1),'best',np.round(value.min(1),1),'range',np.min(out.score.cpu().numpy()),flush=True)
    return g,m,field,box,out,R,t
if __name__=='__main__':geometry_probe29()
