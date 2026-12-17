"""Registration against visible pixels, with explicit camera handedness for the synthetic rasterizer."""
from cadpose09 import CADView,pix_cloud,sample_surface
from parts09 import clouds
from pose09 import *
from veil09 import load_oc,screen
def template9(cat):
    if cat.startswith('pixie'):
        obj,inst=pix_cloud(int(cat[-1]))
        return obj,inst,['unknown']
    if cat in plan9['train']+plan9['dev']+plan9['test']:
        return hull(cat),None,None
    v,c,i,names,_=clouds(cat)
    # The surface() renderer uses y DOWN with row x cross row y = row z, looking toward -z.
    # Undo the old extra y flip when converting Unity coordinates to this simulator.
    obj,inst=sample_surface(v*np.float32([1,-1,1]),c,i,cat)
    return obj,inst,names
def relative_color(img):
    # Downweight global exposure while keeping local albedo and chromatic differences.
    base=normalize_photo(img)
    return torch.cat([base[:,:1],base[:,1:4]*.70+.30*img[:,1:4]/img[:,1:4].sum(1,keepdim=True).clamp_min(.2)],1)
class VisibleViews(Views):
    def __init__(self,cat):
        obj,self.instance,self.designs=template9(cat)
        super().__init__(cat,obj)
        t=relative_color(self.library)
        self.rgb=t[:,1:].flatten(2).contiguous()
        self.norms=self.rgb.square().sum(1)
        self.rgb_weight=.085 if cat.startswith('pixie') else (.51 if self.instance is None else .73)
    def owner(self,pose):
        if self.instance is None:return None
        return CADView.owner(self,pose)
    def offsets(self,border):
        # Candidate center/scale relative to visible box. Crops may contain much less than half of an assembly.
        data=[[x,y,s] for s in (.91,1.,1.17,1.39) for x in (-.21,0,.21) for y in (-.21,0,.21)]
        data+=[[x*s,y*s,s] for s in (1.51,1.93) for x in (-.42,-.2,0,.2,.42) for y in (-.42,0,.42)]
        if border:
            data+=[[x*s,y*s,s] for s in (1.35,1.82,2.34,2.98,3.7) for x in (-.72,-.48,-.24,0,.24,.48,.72)
                            for y in (-.72,-.48,-.24,0,.24,.48,.72) if x or y]
        return gpu9(data)
    def rough(self,photo,keep,box,border):
        offsets=self.offsets(border)
        xy=offsets[:,None,None,:2]+grid9(32)[None]*1.23*offsets[:,None,None,2:]
        t=self.tmask
        cost=[]
        for start in range(0,len(offsets),45):
            sl=slice(start,start+45)
            g=box[:,None,None,None,:2]+box[:,None,None,None,2:]*xy[sl]
            d=len(offsets[sl])
            allq=sample9(torch.cat([photo,keep],1),g.flatten(1,2)).view(len(box),5,d,32,32).transpose(1,2).reshape(-1,5,32,32)
            q=relative_color(allq[:,:4])
            vis=allq[:,4].flatten(1);m=q[:,0].flatten(1)*vis
            c=q[:,1:].flatten(2)
            inter=m@t.T
            fg=(photo[:,:1]*keep).sum((1,2,3))[:,None]*((32/photo.shape[-1])/(1.23*box[:,2:]*offsets[None,sl,2])).square()
            available=vis@t.T
            dice=inter/(.54*fg.reshape(-1,1)+.46*available+.1)
            err=(m*c.square().sum(1))@t.T+m@self.norms.T-2*(c*m[:,None]).flatten(1)@self.rgb.flatten(1).T
            prior=1-available/t.sum(1)[None].clamp_min(1.)
            score=dice-self.rgb_weight*err.clamp_min(0)/inter.clamp_min(1.)-.047*prior
            score=score.view(len(photo),d,-1)-.019*offsets[None,sl,2:].log().abs()
            cost.append(score)
        val,idx=torch.cat(cost,1).max(1)
        quality,rot=val.reshape(len(photo),-1,3).max(2)
        picked=quality.topk(7,dim=1).indices
        views=picked*3+rot.gather(1,picked)
        return torch.cat([self.ang[views],offsets[idx.gather(1,views)]],2),val.gather(1,views)
    def score_visible(self,photo,keep,box,params,level=48):
        # Local camera window in normalized source coordinates; outside query is unobservable.
        flat=params.reshape(-1,6)
        out=[]
        for start in range(0,len(flat),98):
            p=flat[start:start+98]
            ix=torch.arange(start,start+len(p),device='cuda')//(len(flat)//len(photo))
            t=relative_color(self.render(p[:,:3],level,1.12))
            loc=p[:,None,None,3:5]+grid9(level)[None]*1.12*p[:,None,None,5:]
            uv=box[ix,None,None,:2]+box[ix,None,None,2:]*loc
            qq=sample9(torch.cat([photo,keep],1)[ix],uv)
            m=qq[:,0]*qq[:,4]
            q=relative_color(qq[:,:4])
            area=(photo[:,:1]*keep).sum((1,2,3))[ix]*((level/photo.shape[-1])/(1.12*box[ix,2]*p[:,5])).square()
            tv=t[:,0]*qq[:,4]
            both=m*t[:,0]
            n=both.sum((1,2));size=tv.sum((1,2))
            dice=n/(.54*area+.46*size+.10)
            error=(t[:,1:]-q[:,1:]).square().sum(1)
            masked=(both*error.clamp(max=.50)).sum((1,2))/(n+1.)
            prior=1-size/(t[:,0].sum((1,2))+.1)
            out.append(dice-self.rgb_weight*masked-.045*prior-.019*p[:,5].log().abs())
        return torch.cat(out).view(params.shape[:-1])
    @torch.no_grad()
    def fit_visible(self,photo,cover):
        keep=(1-cover.clamp(0,1))
        fg=photo[:,:1]*keep
        box=photo_box(fg[:,0])
        edges=(grid9(96).abs().amax(2)>.955)
        clipped=(fg[:,0,edges]>.26).any(1)
        p=photo.new_zeros((len(fg),7,6))
        s=photo.new_zeros((len(fg),7))
        for flag in (False,True):
            ids=torch.where(clipped==flag)[0]
            if len(ids):p[ids],s[ids]=self.rough(photo[ids],keep[ids],box[ids],flag)
        dirs=torch.cat([torch.zeros(1,6,device='cuda'),torch.eye(6,device='cuda'),-torch.eye(6,device='cuda')])
        for k in range(8):
            step=gpu9([7.5,6,8,.092,.092,.086])*(.742**k)
            shift=step*dirs
            aa=p[:,:,None,:]+shift
            aa[:,:,:,3:]+=shift[:,3:]*(p[:,:,None,5:]-1)
            aa[:,:,:,3:5].clamp_(-2.95,2.95);aa[:,:,:,5].clamp_(.71,4.)
            q=self.score_visible(photo,keep,box,aa,level=48 if k<6 else 60)
            best,ix=q.max(2)
            p=aa.gather(2,ix[:,:,None,None].expand(-1,-1,1,6))[:,:,0]
            rank=best.argsort(1,descending=True)[:,:max(2,6-k)]
            p=p.gather(1,rank[:,:,None].expand(-1,-1,6))
            quality=best.gather(1,rank)
        p[:,:,3:5]=box[:,None,:2]+p[:,:,3:5]*box[:,None,2:]
        p[:,:,5]*=box[:,None,2]
        layers=torch.cat([self.render(v,96,1.) for v in p.reshape(-1,6).split(64)]).view(len(p),2,4,96,96)
        return layers,p,quality,s[:,0]
def reprojection(split='dev',index=1):
    from parts09 import load_group,mesh_pixels
    good,bad,ids,r=load_group(split,index)
    vs,faces,_,_=mesh_pixels(r['key'])
    angles=gpu9([e['view'] for e in r['rows']])
    a,b,t,s=angles.T
    gt=F.interpolate(gpu9(ids>0)[:,None],96,mode='area')>.5
    score=[]
    for sign in (-1,1):
        pp=gpu9(np.ascontiguousarray(vs[:,[0,2,1]]))*.40*gpu9([1,sign,1])
        uv,z=project(pp,rotation(torch.stack([-90-a,b,t],1)),.20)
        box=photo_box(gt[:,0].float())
        center=(uv.amin(1)+uv.amax(1))/2
        uv=uv*s[:,None,None]+box[:,None,:2]-center[:,None]*s[:,None,None]
        masks=[]
        for pts in ((uv+1)*48).cpu().numpy():
            m=np.zeros((96,96),'uint8')
            for ps in np.int32(pts[faces]):cv2.fillConvexPoly(m,ps,1)
            masks.append(m)
        guess=gpu9(np.stack(masks))[:,None]>.5
        score.append(((guess&gt).sum()/((guess|gt).sum())).item())
    return score
if __name__=='__main__':print('reprojection',reprojection())
