"""Generate pose alternatives from nominal models and observed pixels. Do not use training or test answers here."""
from school18 import *
from refine09 import relative_color
from align09 import observe
from hull09 import depth_image
TEACH18=S18/'comparisons'
ROUTES18=['old','image15','image-bridge','appearance']
def asbyte18(a):
    return (255.*a.float().clamp(0,1)).round().byte().cpu().numpy()
def gpuarr18(a):
    return torch.as_tensor(a,device='cuda')
def initmodels18():
    return encoders15(),load_oc(),asset15('image'),model16('image')
def modelspec18():
    return dict(cameras=ROUTES18,weights=sha09(LOCK16),body=sha09(SEAL12),rank_input='RGB, foreground, occlusion scores, RF/DINO tokens, fit and rendered mask, normals, depth and color when known. No ground truth mask, pose or equipment ID.',
        files={n:sha09(A/(n+'.py'))for n in ['candidates18','freepose15','ocpose16','refine09','pose09','features15','rf09','school18']})
class Paint18(VisibleViews):
    def __init__(self,mesh):
        tri,idx,pal=mesh
        obj,_=sample_surface(.4*tri,pal[idx],idx,'unpainted15')
        Views.__init__(self,'painted18',obj)
        t=relative_color(self.library)
        self.rgb=t[:,1:].flatten(2).contiguous()
        self.norms=self.rgb.square().sum(1)
        self.rgb_weight=.73
        self.instance=None
class Spectrum18(Free15):
    """Honor color during the first wide search as well as late boundary refinement."""
    def __init__(self,prev):
        self.__dict__.update(vars(prev))
        self.ang=bank_rotation15()
        bank=torch.cat([relative_color(self.render(x,32,1.23))for x in self.ang.split(72)],0)
        self.tmask=bank[:,0].flatten(1).contiguous()
        self.palette=bank[:,1:].flatten(2).contiguous()
        self.mass=self.palette.square().sum(1)
        self.mats=rotation(self.ang)
    def rough(self,photo,keep,box,border):
        moves=self.offsets(border)
        xy=moves[:,None,None,:2]+grid9(32)[None]*1.23*moves[:,None,None,2:]
        base=(photo[:,:1]*keep).sum((1,2,3))[:,None]
        best=None;where=None
        t=self.tmask
        # Hemispheres of the same silhouette can differ only by internal color or the visible stud pattern.
        fns=torch.cat([t,self.mass,self.palette.flatten(1)],1).half()
        for j in range(0,len(moves),32):
            sl=slice(j,j+32);d=len(moves[sl])
            grid=box[:,None,None,None,:2]+box[:,None,None,None,2:]*xy[sl]
            q=sample9(torch.cat([photo,keep],1),grid.flatten(1,2))
            q=q.view(len(box),5,d,32,32).transpose(1,2).reshape(-1,5,32,32)
            a=relative_color(q[:,:4]);col=a[:,1:].flatten(2)
            avail=q[:,4].flatten(1)
            mask=a[:,0].flatten(1)*avail
            area=base*((32/photo.shape[-1])/(1.23*box[:,2:]*moves[None,sl,2])).square()
            hit=mask@t.T;seen=avail@t.T
            dice=hit/(.54*area.reshape(-1,1)+.46*seen+.1)
            prior=1.-seen/t.sum(1)[None].clamp_min(1.)
            stats=torch.cat([mask*col.square().sum(1),mask,-2*(mask[:,None]*col).flatten(1)],1)
            error=(stats.half()@fns.T).float().clamp_min(0)/(hit+2.)
            score=(dice-.047*prior-.52*error.clamp_max(.55)).view(len(box),d,-1)-.019*moves[None,sl,2:].log().abs()
            v,ix=score.max(1)
            if best is None:best=v;where=ix+j
            else:where=torch.where(v>best,ix+j,where);best=best.maximum(v)
        ids=best.topk(96,1).indices
        scores=best.gather(1,ids);rot=self.mats[ids].flatten(2)
        rows=[]
        for _ in range(7):
            ix=scores.argmax(1,keepdim=True)
            rows.append(ids.gather(1,ix))
            closest=rot.gather(1,ix[:,:,None].expand(-1,-1,9))
            trace=(rot*closest).sum(2)
            scores=scores-.075*F.relu((trace-2.75)/.25)
            scores.scatter_(1,ix,-999.)
        index=torch.cat(rows,1)
        return torch.cat([self.ang[index],moves[where.gather(1,index)]],2),best.gather(1,index)
class Interior18:
    def __init__(self,mesh,count=84000):
        tri,owner,pal=mesh
        norm=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
        weight=np.linalg.norm(norm,axis=1).astype('d')
        rng=np.random.default_rng(SEED18)
        sample=rng.choice(len(weight),size=count,p=weight/weight.sum())
        block=tri[sample]
        u=np.sqrt(rng.random((count,1)));v=rng.random((count,1))
        self.xyz=torch15((block[:,0]*(1-u)+u*(block[:,1]*(1-v)+block[:,2]*v))*.40)
        self.norm=torch15(norm[sample]/weight[sample,None].clip(min=1.e-12))
        self.color=None if pal is None else torch15(pal[owner[sample]])
    def cast(self,p,model,paint,size=80):
        # Use the original model points to reproduce its virtual crop; independent dense sample for internal edges.
        r=rotation(p)
        q=model.xyz@r
        v=q[:,:,:2]*torch15([1.,-1.])/(1-q[:,:,2:])
        lo=v.amin(1);hi=v.amax(1)
        local=self.xyz@r
        face=self.norm@r
        face=torch.where(face[:,:,2:]<0,-face,face)
        z=1-local[:,:,2]
        uv=local[:,:,:2]*torch15([1.,-1.])/z[:,:,None]
        uv=(uv-(hi+lo)[:,None]*.5)*(2*p[:,None,5:]/(hi-lo).amax(1)[:,None,None])+p[:,None,3:5]
        good=uv.abs().amax(2)<1.
        zmin,idx=depth_image(uv,torch.where(good,z,8.),size)
        front=good&(z<=zmin.gather(1,idx)+.006)
        value=(face*.5+.5)
        col=self.color[None].expand_as(face) if paint else torch.zeros_like(face)
        feat=torch.cat([torch.ones_like(value[:,:,:1]),value,(z[:,:,None]-.6)*1.25,col],2)*front[:,:,None]
        flat=idx+torch.arange(len(p),device=p.device)[:,None]*size*size
        out=p.new_zeros(len(p)*size*size,8)
        out.index_add_(0,flat.flatten(),feat.reshape(-1,8))
        a=out.view(len(p),size,size,8).permute(0,3,1,2)
        d=a[:,:1];mapped=a[:,1:]/d.clamp_min(1.)
        binary=(d>0).float();raw=torch.cat([binary,mapped],1)
        blurred=F.avg_pool2d(raw,3,1,1)
        return torch.where((binary==0)&(blurred[:,:1]>.50),blurred/blurred[:,:1].clamp_min(.01),raw)
    def surface(self,p,model,paint):
        rows=[]
        for chunk in p.reshape(-1,6).split(20):rows.append(self.cast(chunk,model,paint))
        return torch.cat(rows).view(*p.shape[:2],8,80,80)
def image_heads18(models,images):
    enc,oc,net15,net16=models
    keys=('token','unmodified','color')
    body=query15(enc,images,controls=False)
    d={k:gpuarr18(body[k])for k in keys}
    d.update(index=torch.arange(len(images),device='cuda'),request=None,keys=None,include=None)
    im=predict15(net15,d)
    amp=prediction16(net16,d)
    old=observe(enc[2],enc[1],list(images))
    scr=screen(oc,old)
    return d['token'],old,scr,im,amp
def versions18(models,images):
    token,old,scr,im,amp=image_heads18(models,images)
    a=radio15(im,images)
    b=screen(models[1],a)
    rough,mask,_=surfaces16('image-bridge',{'image':amp},images,models[1])
    return token,old,scr,im,amp,[(old,scr),(a,b),(rough,mask)]
def solve18(model,inputs):
    layer,p,v,_=visible_fit(model,*inputs)
    return p,v,layer[:,:,0]
def alternatives18(base,rows,paint):
    narrow=solve18(base,rows[0])
    wide=Free15(base,shape=not paint)
    a=solve18(wide,rows[1])
    b=solve18(wide,rows[2])
    # For neutral geometry, cover one additional foreground interpretation with the same wide bank.
    color=solve18(Spectrum18(base)if paint else wide,rows[0])
    return [torch.cat(u,1)for u in zip(narrow,a,b,color)]
def colmesh18(geo,known):
    tri=tri15(geo)[0]
    if not known:return tri,None,None
    u=geo[0]
    assert [x[0]for x in u]==list(range(1,len(u)+1))
    owner=np.concatenate([np.full(len(x[4]),x[0],'i')for x in u])
    pal=np.float32([[0,0,0]]+[x[-1]for x in u])/255.
    return tri,owner,pal
@torch.no_grad()
def proposals18(models,images,mesh,colors,external=None,keep_token=True):
    assert isinstance(images,np.ndarray)and images.shape==(len(colors),384,384,3)
    token,old,scr,im,amp,maps=versions18(models,images)
    obs=torch.cat([old,scr,im[:,None],amp],1)
    dense=Interior18(mesh)
    n=len(images)
    dest=dict(scene=asbyte18(obs),paint=np.array(colors,dtype=bool),rgb=images)
    if keep_token:dest['token']=token.cpu().numpy()
    for paint in (False,True):
        idx=np.flatnonzero(np.asarray(colors)==paint)
        if not len(idx):continue
        base=external if external is not None else Paint18(mesh)if paint else Neutral15(mesh)
        if not paint:base.rgb_weight=0.
        data=[(e[idx],m[idx])for e,m in maps]
        p,v,mask=alternatives18(base,data,paint)
        local=dict(pose=p.cpu().numpy(),fit=v.cpu().numpy(),mask=asbyte18(mask),surface=asbyte18(dense.surface(p,base,paint)))
        for k,val in local.items():
            if k not in dest:dest[k]=np.empty((n,*val.shape[1:]),val.dtype)
            dest[k][idx]=val
    assert np.isfinite(dest['pose']).all()and np.isfinite(dest['fit']).all()and dest['scene'].shape==(n,9,96,96)
    return dest
def cache18(split,i):
    assert split in ('train','dev')and 0<=i<len(entities15(split))
    return TEACH18/split/f'{i:03}.npz'
def content18(split,i):
    p=cache18(split,i)
    h=p.with_suffix('.json')
    z=read09(TEACH18/(split+'.json'))
    assert z['setting']==sha09(TEACH18/'design.json')and z['index'][i]==sha09(h)
    assert read09(h)['record']==sha09(p)
    return unpack18(p)
def prepare18(split,models):
    assert not LOCK18.exists()
    assert read09(CAMP18/'setup.json')==schdef18()
    cfg=TEACH18/'design.json'
    frozen_file(cfg,modelspec18())
    role=sha09(CAMP18/(split+'.json'))
    size=0;index=[];since=perf_counter()
    for i,(domain,key)in enumerate(entities15(split)):
        p=cache18(split,i);mark=p.with_suffix('.json')
        p.parent.mkdir(exist_ok=True,parents=True)
        if not mark.exists():
            src=learn18(split,i)
            m=mesh15(split,i)
            rec=proposals18(models,src['rgb'],m,src['color'])
            assert not set(['truth','orientation','modified','tags'])&set(rec)
            if p.exists():
                prior=unpack18(p)
                for name,z in rec.items():np.testing.assert_allclose(z,prior[name],atol=.002,rtol=.001)
            else:
                with p.open('xb')as f:np.savez(f,**rec)
            frozen_file(mark,dict(source=role,setting=sha09(cfg),images=len(rec['rgb']),group=i,record=sha09(p)))
        r=read09(mark)
        assert r['source']==role and r['setting']==sha09(cfg)and r['group']==i and r['record']==sha09(p)
        index.append(sha09(mark));size+=r['images']
        if i==0 or (i+1)%10==0:print(split,'groups',i+1,'pictures',size,'sec',round(perf_counter()-since,1),flush=True)
    frozen_file(TEACH18/(split+'.json'),dict(setting=sha09(cfg),rows=size,index=index))
if __name__=='__main__':
    cv2.setNumThreads(1);torch.set_num_threads(2)
    models=initmodels18()
    for role in sys.argv[1:]:prepare18(role,models)
