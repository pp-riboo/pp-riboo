"""Estimate a pose from the observed RGB and an intact CAD, while allowing one piece to be genuinely absent."""
from madpack11 import LAB,DEMO,verify11,packet11,geometry11,animal,ref_key,cohorts11
from audipose10 import panel_for,observe,screen,VisibleViews,layers9
from register09 import visible_fit
from pose09 import grid9,sample9
from scopeprep11 import *
def bright_colors(r):
    a=r.permute(0,3,1,2).float()
    return torch.cat([.52*a,.48*a/(a.sum(1,keepdim=True)+.10)],dim=1)
def rendered11(key,p,size=96):
    # Compare very different alternative camera poses without any intervention from an annotated photograph.
    data=layers9(key,p,size=size)
    raw=to_gpu({'r':data})['r']
    from peel09 import surfaces
    color=torch.as_tensor(surfaces(key)[3],device=p.device,dtype=p.dtype)
    def shade(k):
        n=raw[:,:,:,k].long()
        rgb=color[n]*(raw[:,:,:,k+1:k+2].float()/206.)+.20*raw[:,:,:,k+2:k+3].float()
        return n,rgb.clamp(0,255)/255.
    ids,a=shade(0);other,b=shade(3)
    return ids,other,a,b
def averagecost(q,front,back,rc,m,top,seen):
    # Approximate photometric compatibility. Suppress global exposure variation in a fitted pose.
    color=q[:,1:4]
    w=(m*top*seen)[:,None]
    ratio=(w*color).sum((1,2,3),keepdim=True)/((w*front).sum((1,2,3),keepdim=True).clamp(min=.1))
    ratio=ratio.clamp(.60,1.4)
    def compare(x,fg):
        a=(x*ratio).clamp(0,1)
        h=a/(a.sum(1,keepdim=True)+.10)
        c=color/(color.sum(1,keepdim=True)+.10)
        e=.65*(a-color).abs().mean(1)+.35*(h-c).abs().mean(1)
        return ((m-fg).abs()+2.1*fg*m*e.clamp_max(.50))*seen
    return compare(front,top),compare(back,rc)
def edit_score11(renders,query,params,offset):
    # area, raw and cost are computed separately at every candidate installation.
    ids,other,a,b=renders
    grid=grid9(ids.shape[-1])
    shift=params[:,None,3:5]+params[:,None,5:6]*offset[None,:,:2]
    scale=params[:,None,5:6]*offset[None,:,2:]
    pts=(grid[None,None]-params[:,None,None,None,3:5])*offset[None,:,None,None,2:]+shift[:,:,None,None,:]
    q=sample9(query,pts.flatten(1,2)).view(len(query),5,len(offset),*ids.shape[1:]).permute(0,2,1,3,4).reshape(-1,5,*ids.shape[1:])
    k=len(offset)
    slot=ids.repeat_interleave(k,0);top=(slot>0).float()
    rc=(other>0).float().repeat_interleave(k,0)
    front=a.permute(0,3,1,2).repeat_interleave(k,0)
    back=b.permute(0,3,1,2).repeat_interleave(k,0)
    inside=(pts.abs().amax(4)<1.).float().reshape_as(top)
    m=q[:,0];seen=(1-q[:,4]).clamp(0,1)*inside
    pa,pb=averagecost(q,front,back,rc,m,top,seen)
    def grouped(v):
        return v.new_zeros((len(v),MAXS+1)).scatter_add_(1,slot.flatten(1),v.flatten(1))[:,1:]
    area=grouped(seen)
    gain=grouped(pa-pb)
    profit=(gain-.13*area-1.25).amax(1).clamp(min=0)
    full=pa.sum((1,2))
    denom=((m+top)*seen).sum((1,2)).clamp(min=24)
    lost=(top*(1-inside)).sum((1,2))/top.sum((1,2)).clamp_min(1)
    invalid=(top*seen).sum((1,2))<38.
    raw=(full-.76*profit)/denom+.07*lost+.15*invalid
    change=(shift-params[:,None,3:5]).abs().sum(2)+.27*offset[:,2].sub(1).abs()
    result=raw.reshape(len(params),k)+.10*change
    val,ix=result.min(1)
    z=torch.cat([params[:,:3],shift[torch.arange(len(params)),ix],scale[torch.arange(len(params)),ix]],1)
    return val,z
def refine_geometry11(key,obs,cover,p):
    n=len(p)
    device=p.device
    query=torch.cat([obs,cover],1)
    best=p
    # First explore orientation and scale around both whole-object hypotheses. Then localize more closely.
    for span,size in [([6.,6.,4.,.079,.072],64),([2.6,2.6,2.,.037,.031],96)]:
        dirs=p.new_tensor([[0,0,0],[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,-1],[0,0,1]])*p.new_tensor(span[:3])
        offset=p.new_tensor([[dx*span[3],dy*span[3],1+s*span[4]]for dx in [0,1,-1]for dy in [0,1,-1]for s in [0,1,-1]])
        probes=best[:,:,None].expand(-1,-1,len(dirs),-1).clone()
        probes[:,:,:,:3]+=dirs
        probes=probes.reshape(n,-1,6)
        count=probes.shape[1]
        u=probes.flatten(0,1)
        raw=rendered11(key,u,size)
        results=[]
        for i in range(0,len(u),15):
            index=slice(i,i+15)
            row=torch.arange(i,min(len(u),i+15),device=device)//count
            results.append(edit_score11([q[index]for q in raw],query[row],u[index],offset))
        score,new=map(torch.cat,zip(*results))
        score=score.view(n,count)
        # Soft upright prior valid for a standing toy on a surface. Alternative poses may still win.
        score+=.033*(new[:,1].view(n,count)<-9.).float()
        cost,j=score.topk(2,dim=1,largest=False)
        best=new.view(n,count,6)[torch.arange(n,device=device)[:,None],j]
    return best,cost
def pose_features11(net,key,model,obs,c,initial,params,values,ims,rows):
    fixed,err=refine_geometry11(key,obs,c,params)
    layer=model.render(fixed.reshape(-1,6),96,1.).view(len(params),2,4,96,96)
    def process(p,l,quality):
        capture=panel_for(key,net,obs,c,p,l,quality)
        # No step history available on these four photographs. The score is computed over all placements.
        result=all_sites11(capture,ims,rows,list(range(1,len(rows)+1)))
        result['new'][:]=False
        result['camera']=p[:,0].cpu().numpy()
        return result
    return {'plain':process(params,initial,values),'robust':process(fixed,layer,values)}
@torch.no_grad()
def extract11(net,head,oc,cat,images):
    rows=animal(cat)
    key=ref_key(cat)+'-corrected'
    geo=handed11(geometry11(cat))
    batch=[]
    with adapted(key,geo):
        model=VisibleViews(key)
        for i in range(0,len(images),8):
            ims=list(images[i:i+8])
            obs=observe(net,head,ims);c=screen(oc,obs)
            layer,p,v,_=model.fit_visible(obs,c)
            batch.append(pose_features11(net,key,model,obs,c,layer,p,v,ims,rows))
            if i%64==0:print('physical field',cat,i,len(images),flush=True)
    return {k:concat11([r[k]for r in batch])for k in batch[0]}
def madinputs11():
    sealed_omr()
    return dict(components=verify11(),packet=sha09(LAB/'photos.json'),model=sha09(SCORE/'locked.json'),
        files={k:sha09(A/k)for k in ['madpack11.py','madpose11.py','scopeprep11.py','audipose10.py','scopecam11.py']})
def prepare_real11(split):
    torch.set_num_threads(2);cv2.setNumThreads(1)
    assert split in ('fit','audit')
    if split=='audit':assert (LAB/'locked.json').exists()
    frozen_file(LAB/'input-config.json',madinputs11())
    net,head=load9();oc=load_oc()
    for kind,case in cohorts11():
        if (split=='audit')!=(kind=='test'):continue
        fp=LAB/(case+'.json')
        if fp.is_file():
            read_real11(case,'plain')
            continue
        x=extract11(net,head,oc,case,packet11(case))
        out={}
        for k,d in x.items():
            p=LAB/(case+'-'+k+'.npz')
            if not p.exists():
                with p.open('xb')as f:np.savez(f,**d)
            else:
                with np.load(p,allow_pickle=False)as f:
                    for name in d:np.testing.assert_allclose(f[name],d[name],atol=.002,rtol=.001)
            out[k]=sha09(p)
        frozen_file(fp,dict(hashes=out,inputs=sha09(LAB/'input-config.json')))
        print('sealed observations',case,flush=True)
def read_real11(case,mode):
    fp=LAB/(case+'.json')
    assert read09(LAB/'input-config.json')==madinputs11()
    record=read09(fp);f=LAB/(case+'-'+mode+'.npz')
    assert sha09(f)==record['hashes'][mode]and sha09(LAB/'input-config.json')==record['inputs']
    with np.load(f,allow_pickle=False)as q:return dict(q)
if __name__=='__main__':prepare_real11(sys.argv[1])
