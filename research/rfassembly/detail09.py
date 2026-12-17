"""Surface cues from a full-resolution photograph, calibrated intact renders and the same RF/DINO features."""
from align09 import scenes,observe,load9
from evidence09 import difference,runback
from register09 import *
from variants09 import blind,train_add,varied_real
from occlusion09 import load_meta
from functools import lru_cache
@lru_cache(maxsize=3)
def normal_bank(cat):
    rgb,sil,meta,_=normal_views(cat)
    full=torch.cat([gpu9(sil[:,None]),gpu9(rgb).permute(0,3,1,2)/255],1)
    return full,gpu9(meta[:,:3,:3]),hull(cat)
@torch.no_grad()
def surface_map(cat,p,ref):
    # Estimate texture using the four closest calibrated directions. Never read a defective model.
    library,cam,(pts,_,tan,step)=normal_bank(cat)
    r=rotation(p)
    near=((r[:,:,2])@cam[:,:,2].T).topk(4,dim=1).indices
    uv,z=project(pts,r,tan)
    center=(uv.amax(1)+uv.amin(1))/2
    radius=(uv.amax(1)-uv.amin(1)).amax(1)/2
    g=(uv-center[:,None])*(p[:,5]/radius)[:,None,None]+p[:,None,3:5]
    depth,index=depth_image(g,torch.where(g.abs().amax(2)<1.,z,8.),96)
    raw=depth.view(len(p),1,96,96)
    depth=torch.where(raw<2,raw,-F.max_pool2d(-raw,5,1,2))
    m=(depth<2)*ref[:,:1]
    # Lift each target pixel with a valid front-surface depth, then sample normal views.
    xy=(grid9(192)[None]-p[:,None,None,3:5])*(radius/p[:,5])[:,None,None,None]+center[:,None,None]
    t=F.interpolate(depth.clamp(max=1.5),192,mode='nearest').permute(0,2,3,1)
    point=torch.cat([xy*gpu9([tan,-tan])*t,1-t],3).view(len(p),-1,3)
    world=point@r.transpose(1,2)
    total=world.new_zeros(len(p),3,192,192);mass=world.new_zeros(len(p),1,192,192)
    for k in range(4):
        ii=near[:,k]
        uv2,d=project(world,cam[ii],tan)
        # Test visibility from each reference, including partial front/back self-occlusion.
        u0,z0=project(pts,cam[ii],tan)
        zbuf,_=depth_image(u0,z0,128)
        zbuf=-F.max_pool2d(-zbuf.view(-1,1,128,128),3,1,1)
        grid=uv2.view(len(p),192,192,2)
        err=(sample9(zbuf,grid)-d.view(-1,1,192,192)).abs()
        a=sample9(library[ii],grid)
        w=a[:,:1]*torch.exp(-err/(step*2.5))*(1./(1+k*.4))
        total+=a[:,1:]*w
        mass+=w
    refbig=F.interpolate(ref,192,mode='bilinear',align_corners=False)
    color=torch.where(mass>.025,total/mass.clamp_min(.025),refbig[:,1:])
    return torch.cat([refbig[:,:1],color],1)
def derivative(x):
    # Sub-cell edge density and high-pass detail at stud-sized scales. No claim of a stud ID.
    a=x.mean(1,keepdim=True)
    def mean(k):return F.avg_pool2d(a,k,1,k//2,count_include_pad=False)
    ex=F.pad((a[:,:,:,2:]-a[:,:,:,:-2]).abs(),(1,1,0,0))
    ey=F.pad((a[:,:,2:]-a[:,:,:-2]).abs(),(0,0,1,1))
    return torch.cat([ex,ey,ex+ey,(a-mean(5)).abs(),(mean(3)-mean(9)).abs(),(a-mean(7)).relu()],1)
@torch.no_grad()
def texture9(net,photo,normal,mask,obstruction):
    # RGB is used at its original 384px network resolution; no inferred point, pose angle, or ID input.
    n=F.interpolate(normal,384,mode='bilinear',align_corners=False)
    fg=F.interpolate(mask,384,mode='bilinear',align_corners=False)
    keep=1-F.interpolate(obstruction,384,mode='bilinear',align_corners=False)
    h=n[:,:1]
    q=photo
    t=n[:,1:]
    # Visibility rather than class defines whether evidence should be compared.
    current=q*fg+.5*(1-fg);target=t*h+.5*(1-h)
    joined=torch.cat([current*keep+target*(1-keep),target])
    joined=(joined-gpu9([.485,.456,.406])[None,:,None,None])/gpu9([.229,.224,.225])[None,:,None,None]
    with torch.autocast('cuda',dtype=torch.bfloat16):
        a,b=F.normalize(runback(net,joined).float(),dim=1).chunk(2)
    d=difference(a,b)
    low=lambda x:F.avg_pool2d(x,8)
    exp=low(h*keep)
    same=low(fg*h*keep)
    curr=low(derivative(q)*fg*keep)
    ref=low(derivative(t)*h*keep)
    density=low(derivative(q)*keep)*exp
    compare=torch.cat([d*exp,d*same,curr*exp,ref,(curr-ref).abs()*same,density],1)
    assert compare.shape[1]==34
    return compare
def full_resolution(name):
    if name in ['train-extra','dev-blind','test-blind']:
        images,meta=train_add() if name=='train-extra' else blind(name.split('-')[0])
        return images,[r['category'] for r in meta]
    if name.endswith('-partial'):
        images,meta=varied_real(name.split('-')[0])
        return images,[r['category'] for r in meta]
    imgs,rows=scenes(name)
    return [imgs[i] for i,*_ in rows],[r[3] for r in rows]
@torch.no_grad()
def describe(net,images,groups,data):
    x=data['obs']
    allx=x.new_zeros((len(groups),34,48,48),dtype=torch.float16)
    for cat in sorted(set(groups)):
        ids=[i for i,k in enumerate(groups) if k==cat]
        for j in range(0,len(ids),10):
            ix=ids[j:j+10]
            # Detect order or RGB mismatches before creating a feature cache.
            rgb=gpu9(np.stack([images[i] for i in ix])).permute(0,3,1,2)/255
            assert (F.avg_pool2d(rgb,4)-x[ix,1:]).abs().amax()<.001
            normal=surface_map(cat,data['p'][ix,0],data['layers'][ix,0])
            allx[ix]=texture9(net,rgb,normal,x[ix,:1],data['cover'][ix]).half()
    return allx
def detailset(net,name):
    path=D9/f'{name}-detail.npz'
    if path.exists():return
    images,groups=full_resolution(name)
    reg=load_reg(name)
    z=describe(net,images,groups,reg)
    assert torch.isfinite(z).all()
    with path.open('xb') as f:np.savez(f,x=z.cpu().numpy())
    print('surface detail',name,len(z),flush=True)
def detail_batch(net,split):
    if split=='test':assert (D9/'sealed.json').exists()
    for name in names9(split,'real')+[split+'-partial',split+('-extra' if split=='train' else '-blind')]:detailset(net,name)
if __name__=='__main__':
    cv2.setNumThreads(1)
    net,head=load9()
    for s in ['dev','train']:detail_batch(net,s)
