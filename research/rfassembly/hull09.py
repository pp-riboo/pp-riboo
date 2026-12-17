"""Calibrated visual hull from intact RGB. Geometry prior only. No CAD identifiers inferred."""
from sources09 import *
import torch
from torch.nn import functional as F
def gpu9(x):return torch.as_tensor(x,device='cuda',dtype=torch.float32)
def project(points,R,tan):
    # Blender c2w coordinates, camera centers normalized to unit distance.
    local=points@R
    depth=1-local[:,:,2]
    return local[:,:,:2]*gpu9([1,-1])/(depth[:,:,None]*tan),depth
def gather(texture,uv,method='bilinear'):
    return F.grid_sample(texture,uv[:,None],mode=method,padding_mode='zeros',align_corners=False)[:,:,0]
def depth_image(uv,z,width):
    idx=((uv+1)*width*.5).long()
    idx=(idx[:,:,1]*width+idx[:,:,0]).clamp(0,width*width-1)
    buf=uv.new_full((len(uv),width*width),4.)
    buf.scatter_reduce_(1,idx,z,'amin',include_self=True)
    return buf,idx
@torch.no_grad()
def carve(cat,res=112,diagnose=False):
    rgb,sil,meta,fov=normal_views(cat)
    tan=math.tan(fov/2)
    radii=np.linalg.norm(meta[:,:3,3],axis=1)
    assert np.max(np.abs(meta[:,:3,3]/radii[:,None]-meta[:,:3,2]))<.001
    assert len(rgb)==210
    poses=gpu9(meta[:,:3,:3])
    masks=gpu9(sil[:,None])
    colors=gpu9(rgb).permute(0,3,1,2)/255
    step=.84/res
    a=(torch.arange(res,device='cuda')-(res-1)/2)*step
    allxyz=torch.stack(torch.meshgrid(a,a,a,indexing='ij'),-1).reshape(-1,3)
    keep=torch.arange(len(allxyz),device='cuda')
    permutation=np.random.default_rng(1291).permutation(len(sil))
    fit=permutation[20:] if diagnose else permutation
    dilated=F.max_pool2d(masks,3,1,1)
    for group in (fit[:7],fit[7:35],fit[35:]):
        group=torch.as_tensor(group,device='cuda')
        saved=[]
        for ix in keep.split(65536):
            available=ix.new_zeros(len(ix),dtype=torch.float32)
            for k in group.split(24):
                uv,_=project(allxyz[ix],poses[k],tan)
                available+=(gather(dilated[k],uv)[:,0]>.40).sum(0)
            saved.append(ix[available>=len(group)-int(len(group)*.008)])
        keep=torch.cat(saved)
    occ=torch.zeros(res**3,device='cuda')
    occ[keep]=1
    inside=1-F.max_pool3d(1-occ.view(1,1,res,res,res),3,stride=1,padding=1).flatten()
    points=allxyz[keep[inside[keep]<.5]]
    assert 800<len(points)<175000
    # Assign colors only from cameras that see the surface. AABB corners are never labels.
    total=torch.zeros((len(points),3),device='cuda')
    norm=torch.zeros((len(points),1),device='cuda')
    for k in torch.as_tensor(fit,device='cuda').split(20):
        uv,dep=project(points,poses[k],tan)
        z,idx=depth_image(uv,dep,128)
        local=-F.max_pool2d(-z.view(-1,1,128,128),3,stride=1,padding=1).flatten(1)
        visible=(dep-local.gather(1,idx))<step*1.65
        rgb_q=gather(colors[k],uv).transpose(1,2)
        w=(visible&(gather(masks[k],uv)[:,0]>.95)).float()
        total+=(w[:,:,None]*rgb_q).sum(0)
        norm+=w.sum(0)[:,None]
    col=total/norm.clip(min=1)
    reliable=norm[:,0]>0
    col[~reliable]=col[reliable].mean(0)
    if diagnose:
        idx=permutation[:20]
        uv,z=project(points,poses[idx],tan)
        depth,_=depth_image(uv,z,128)
        pred=F.max_pool2d((depth<3).float().view(-1,1,128,128),3,1,1)
        pred=-F.max_pool2d(-pred,3,1,1)>.5
        gt=F.avg_pool2d(masks[idx],2)>.5
        inter=(pred&gt).sum((1,2,3));union=(pred|gt).sum((1,2,3))
        ious=(inter/union).cpu().numpy()
        print('holdout hull',cat,len(points),round(float(ious.mean()),4),round(float(ious.min()),4),flush=True)
        return float(ious.mean())
    dest=D9/(cat+'-hull.npz')
    if not dest.exists():
        with dest.open('xb') as f:
            np.savez(f,points=points.cpu().numpy(),colors=col.cpu().numpy(),resolution=res,
                confidence=norm[:,0].cpu().numpy(),tan=tan,step=step,pose=meta[:,:3,:3])
    print('carved',cat,len(keep),len(points),round(float(reliable.float().mean()),4),flush=True)
def hull(cat):
    permitted(cat)
    with np.load(D9/(cat+'-hull.npz')) as f:
        return gpu9(f['points']),gpu9(f['colors']),float(f['tan']),float(f['step'])
def main():
    torch.set_num_threads(3);cv2.setNumThreads(1)
    sample={}
    for cat in ('Bird','Parrot','Scorpion','Unicorn','Whale'):sample[cat]=carve(cat,diagnose=True)
    for cat in plan9['train']+plan9['dev']:
        if not (D9/(cat+'-hull.npz')).exists():carve(cat)
    if not (D9/'shapes.json').exists():save09(D9/'shapes.json',dict(hold20=sample,code=sha09(A/'hull09.py')))
if __name__=='__main__':main()
