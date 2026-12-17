"""Multi-hypothesis template fitting. No photo masks, poses or error labels provided at inference."""
from hull09 import *
from functools import lru_cache
@lru_cache(maxsize=12)
def grid9(n):
    a=(torch.arange(n,device='cuda')+.5)*2/n-1
    return torch.stack(torch.meshgrid(a,a,indexing='ij')[::-1],dim=-1)
def rotation(ang):
    a,e,r=torch.deg2rad(ang[:,:3]).unbind(1)
    ca,sa,ce,se,cr,sr=a.cos(),a.sin(),e.cos(),e.sin(),r.cos(),r.sin()
    i=torch.stack([-sa,ca,torch.zeros_like(a)],1)
    j=torch.stack([-ca*se,-sa*se,ce],1)
    k=torch.stack([ca*ce,sa*ce,se],1)
    return torch.stack([i*cr[:,None]+j*sr[:,None],j*cr[:,None]-i*sr[:,None],k],2)
def sample9(a,g):
    return F.grid_sample(a,g,mode='bilinear',padding_mode='zeros',align_corners=False)
def photo_box(fg):
    boxes=[]
    for m in fg.detach().cpu().numpy():
        binary=(m>.46).astype(np.uint8)
        count,labels,stats,_=cv2.connectedComponentsWithStats(binary)
        if count==1:boxes.append([0,0,.48]);continue
        sizes=stats[1:,-1];large=np.r_[False,sizes>max(2,.018*sizes.max())]
        yy,xx=np.nonzero(large[labels])
        if len(xx)<10:boxes.append([0,0,.48]);continue
        a,b=np.quantile(np.stack([xx,yy],1),[.003,.997],axis=0)
        boxes.append([*((a+b+1)/len(m)-1),max(7,(b-a).max()+1)/len(m)])
    return gpu9(np.asarray(boxes))
def colorize(uv,dep,col,n):
    # Splat the closest samples of the surface; average only those within a narrow depth band.
    valid=uv.abs().amax(2)<1.
    dep=torch.where(valid,dep,dep.new_tensor(8.))
    z,idx=depth_image(uv,dep,n)
    cluster=((dep<=z.gather(1,idx)+.008)&valid).float()
    ind=idx+(torch.arange(len(dep),device='cuda')*(n*n))[:,None]
    pts=col[None]*cluster[:,:,None]
    buf=dep.new_zeros(len(dep)*n*n,4)
    buf.index_add_(0,ind.flatten(),torch.cat([cluster[:,:,None],pts],2).reshape(-1,4))
    f=buf.view(-1,n,n,4).permute(0,3,1,2)
    den=f[:,:1];color=f[:,1:]/den.clamp_min(1)
    m=(den>0).float()
    # Fill subpixel holes; keep genuine major openings.
    b=F.avg_pool2d(torch.cat([m,color],1),3,1,1)
    fill=(1-m)*(b[:,:1]>.48)
    return torch.cat([m+fill,color+fill*b[:,1:]/b[:,:1].clamp_min(.1)],1)
def normalize_photo(img):
    m=img[:,:1]
    rgb=img[:,1:4]
    mean=(m*rgb).sum((1,2,3),keepdim=True)/(m.sum((1,2,3),keepdim=True)*3+.01)
    return torch.cat([m,(rgb*(.50/mean.clamp(.20,.80)).sqrt()).clamp(0,1)],1)
class Views:
    def __init__(self,cat,obj=None):
        self.cat=cat
        self.xyz,self.col,self.tan,_=hull(cat) if obj is None else obj
        # Uniform 3D directions, including undersides. No category-specific camera bounds.
        self.ang=gpu9([[a,e,r] for e in range(-84,85,12)
                      for a in range(0,360,12 if abs(e)<=60 else 24) for r in [-18,0,18]])
        self.library=torch.cat([self.render(v,32,1.23) for v in self.ang.split(96)])
        T=normalize_photo(self.library)
        mask=T[:,0].flatten(1)
        self.tmask=mask.contiguous()
        self.rgb=T[:,1:].flatten(2).contiguous()
        self.norms=self.rgb.square().sum(1)
    def project(self,params):
        uv,dep=project(self.xyz,rotation(params),self.tan)
        lo,hi=uv.amin(1),uv.amax(1)
        mid=(lo+hi)/2;radius=(hi-lo).amax(1)/2
        return (uv-mid[:,None,:])/radius[:,None,None],dep
    def render(self,p,n,extent=1.5):
        uv,dep=self.project(p)
        if p.shape[1]>3:
            uv=uv*p[:,None,5:6]+p[:,None,3:5]
        return colorize(uv/extent,dep,self.col,n)
    def coarse(self,photo,box):
        # Search center and scale offsets so a missing extremity need not be centered in the crop.
        offsets=gpu9([[x,y,s] for s in (1.,1.18,1.38,.89) for x in (-.20,0,.20) for y in (-.20,0,.20)])
        local=offsets[:,None,None,:2]+grid9(32)[None]*1.23*offsets[:,None,None,2:]
        g=box[:,None,None,None,:2]+box[:,None,None,None,2:]*local
        q=sample9(photo,g.flatten(1,2)).view(len(box),4,len(offsets),32,32).transpose(1,2).reshape(-1,4,32,32)
        q=normalize_photo(q)
        m=q[:,0].flatten(1)
        c=q[:,1:].flatten(2)
        t=self.tmask
        # Matcher reports full foreground coverage, penalizing missing observed evidence more than excess template.
        inter=m@t.T
        fg=photo[:,0].sum((1,2))[:,None]*((32/photo.shape[-1])/(1.23*box[:,2:]*offsets[None,:,2])).square()
        dice=inter/(.55*fg.reshape(-1,1)+.45*t.sum(1)[None]+.01)
        err=(m*c.square().sum(1))@t.T + m@self.norms.T-2*(c*m[:,None]).flatten(1)@self.rgb.flatten(1).T
        score=(dice-.35*err.clamp_min(0)/inter.clamp_min(1)).view(len(photo),len(offsets),-1)
        scores,idx=score.max(1)
        # Keep the strongest proposal per yaw/elevation, irrespective of roll.
        quality,roll=scores.reshape(len(photo),-1,3).max(2)
        ids=quality.topk(5).indices
        views=ids*3+roll.gather(1,ids)
        best=torch.cat([self.ang[views],offsets[idx.gather(1,views)]],2)
        return best,scores.gather(1,views)
    def loss(self,obs,p):
        n=obs.shape[-1]
        flat=p.reshape(-1,6)
        scores=[]
        for start in range(0,len(flat),112):
            t=normalize_photo(self.render(flat[start:start+112],n,1.65))
            ix=torch.arange(start,start+len(t),device='cuda')//(len(flat)//len(obs))
            q=obs[ix]
            m=q[:,0];b=t[:,0]
            inter=m*b
            count=inter.sum((1,2))
            tp=count/(.55*m.sum((1,2))+.45*b.sum((1,2))+.01)
            dif=(t[:,1:]-q[:,1:]).square().sum(1)
            penalty=(inter*dif.clamp(max=.8)).sum((1,2))/(count+1)
            scores.append(tp-.30*penalty)
        return torch.cat(scores).reshape(p.shape[:-1])
    @torch.no_grad()
    def fit(self,photo):
        # photo Bx4x96x96: predicted mask, RGB. All refinement is inference only.
        box=photo_box(photo[:,0])
        p,coarse=self.coarse(photo,box)
        g=box[:,None,None,:2]+box[:,None,None,2:]*grid9(48)*1.65
        obs=normalize_photo(sample9(photo,g))
        dirs=torch.cat([torch.zeros(1,6,device='cuda'),torch.eye(6,device='cuda'),-torch.eye(6,device='cuda')])
        for k in range(6):
            step=gpu9([8,7,9,.108,.108,.105])*(.72**k)
            aa=p[:,:,None,:]+step*dirs
            aa[:,:,:,3:5].clamp_(-.34,.34);aa[:,:,:,5].clamp_(.78,1.5)
            score=self.loss(obs,aa)
            best,ix=score.max(2)
            p=aa.gather(2,ix[:,:,None,None].expand(-1,-1,1,6))[:,:,0]
            rank=best.argsort(1,descending=True)[:,:max(2,5-k)]
            p=p.gather(1,rank[:,:,None].expand(-1,-1,6))
            quality=best.gather(1,rank)
        # Pose parameters below give full-frame normalized x,y and size.
        p[:,:,3:5]=box[:,None,:2]+p[:,:,3:5]*box[:,None,2:]
        p[:,:,5]*=box[:,None,2]
        layers=[]
        for part in p.reshape(-1,6).split(96):
            # Crop points beyond FOV rather than clamp them to the image border.
            uv,dep=self.project(part)
            uv=uv*part[:,None,5:]+part[:,None,3:5]
            h=colorize(uv,dep,self.col,96)
            h[:,:,0]=0;h[:,:,-1]=0;h[:,:,:,0]=0;h[:,:,:,-1]=0
            layers.append(h)
        projected=torch.cat(layers).view(len(p),p.shape[1],4,96,96)
        return projected,p,quality,coarse[:,0]
if __name__=='__main__':
    torch.set_num_threads(3)
    for cat in ['Bird','Parrot','Unicorn']:
        rgb,sil,meta,fov=normal_views(cat)
        a=Views(cat)
        sel=list(range(0,210,13))
        obs=F.interpolate(torch.cat([gpu9(sil[sel,None]),gpu9(rgb[sel]).permute(0,3,1,2)/255],1),96,mode='area')
        h,p,v,b=a.fit(obs)
        truth=gpu9(meta[sel,:3,:3])
        s=torch.rad2deg(torch.arccos(((rotation(p[:,0])*truth).sum((1,2))/2-.5).clamp(-1,1)))
        print(cat,float(v[:,0].mean()),float(b.mean()),float(s.median()),int((s<15).sum()),len(s),flush=True)
