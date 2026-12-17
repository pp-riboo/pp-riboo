"""Project visible proxy parts, then align intact reference evidence in query coordinates."""
from geometry06 import *
from evaluate05 import project
def gpu(x):return torch.as_tensor(x,dtype=torch.float32,device='cuda')
def coords(n):
    a=torch.arange(n,device='cuda',dtype=torch.float32)-(n-1)/2
    return torch.stack(torch.meshgrid(a,a,indexing='ij')[::-1],-1)
def bounds(fg):
    boxes=[]
    for q in fg.cpu().numpy():
        y,x=np.where(q>.45)
        if len(y)<6:boxes.append([15.5,15.5,13]);continue
        a,b=np.quantile(np.stack([x,y],1),[.01,.99],axis=0)
        boxes.append([*((a+b)/2),max(5,(b-a).max()+1)])
    return gpu(np.array(boxes))
def pose(cat,fg,rgb):
    ids,col,adj,angles=library(cat)
    lib=gpu(ids)[:,None]
    labels=lib[:,0,1::3,1::3].long()
    m=(labels>0).float().flatten(1)
    c=gpu(col)[labels].reshape(len(m),-1,3)/255
    b=bounds(fg)
    # Permit incomplete silhouettes to be smaller and off center.
    offsets=gpu([[x,y,s] for x in (0,-.09,.09) for y in (0,-.09,.09) for s in (1.,1.16,.90)])
    centers=b[:,None,:2]+b[:,None,2:]*offsets[None,:,:2]
    scale=b[:,None,2]*offsets[None,:,2]/(.89*32)
    grids=centers[:,:,None,None,:]+scale[:,:,None,None,None]*coords(32)
    q=F.grid_sample(torch.cat([fg[:,None],rgb],1),(grids.flatten(1,2)-15.5)/16,align_corners=False)
    u=q[:,0].reshape(-1,1024)
    color=q[:,1:].transpose(1,2).transpose(2,3).reshape(-1,1024,3)
    overlap=u@m.T
    dice=2*overlap/(u.sum(1)[:,None]+m.sum(1)[None]+1)
    err=(u*color.square().sum(-1))@m.T+u@(m*c.square().sum(-1)).T-2*(color*u[:,:,None]).flatten(1)@(c*m[:,:,None]).flatten(1).T
    score=dice-.52*err/overlap.clamp_min(1)
    score=score.view(len(b),-1,len(m))
    v,ix=score.flatten(1).max(1)
    j=ix//len(m);h=ix%len(m);k=torch.arange(len(b),device='cuda')
    grid=(coords(32)+15.5-centers[k,j,None,None])/(16*scale[k,j,None,None,None])
    visible=F.grid_sample(lib[h],grid,mode='nearest',align_corners=False)[:,0].long()
    return visible,gpu(col)/255,gpu(adj),gpu(angles)[h],v

def neighbors(ids,adj,d,fg,rgb,conf,colors):
    # Only visible 3D groups can vote, with soft empirical support from the query.
    hot=F.one_hot(ids.flatten(1),len(adj)+1)[:,:,1:].float()
    size=hot.sum(1);w=hot.transpose(1,2)/size[:,:,None].clamp_min(1)
    pos=coords(32).view(1,-1,2)
    centers=w@pos
    occ=w@fg
    disp=(w@(pos*fg))/occ.clamp_min(.1)-centers
    pooled=F.normalize(w@d,dim=-1)
    obs=torch.cat([occ,w@conf,w@rgb,disp/3],-1)
    graph=adj[None]*(size>0)[:,None,:]
    graph=graph/graph.sum(2,keepdim=True).clamp_min(1)
    links=disp-graph@disp
    return hot,size,pooled,obs,graph,links,colors[ids].reshape(len(ids),-1,3)

@torch.no_grad()
def match(cat,bank,queries):
    f,d,conf,rgb,tex=[bank[k] for k in ('fg','desc','conf','rgb','texture')]
    rgb=rgb*gpu([.229,.224,.225])[None,:,None,None]+gpu([.485,.456,.406])[None,:,None,None]
    ids,col,adj,angles,fit=pose(cat,f,rgb)
    d,conf,rgb,tex=[v.flatten(2).transpose(1,2).contiguous() for v in (d,conf,rgb,tex)]
    fg=f.reshape(len(f),-1,1)
    hot,sz,pool,obs,graph,links,tint=neighbors(ids,adj,d,fg,rgb,conf,col)
    # Registration uses a low-dimensional whole-object descriptor followed by local search.
    small=torch.cat([F.normalize(d[:,:,:48],dim=2)*fg,rgb*fg,fg],-1)
    small=F.normalize(small.flatten(1),dim=1)
    shape=F.normalize(sz.sqrt(),dim=1)
    sim=small@small.T+.20*(shape@shape.T)
    xy=coords(32).reshape(-1,2)
    shifts=gpu([[i,j] for i in range(-2,3) for j in range(-2,3)])
    sample=xy[None]+shifts[:,None]
    loc=(sample+15.5).long().clamp(0,31)
    idx=loc[:,:,1]*32+loc[:,:,0]
    # Select three different intact photos, each with one translation.
    for row,i,refs in queries:
        cand=refs[sim[i,refs].topk(min(9,len(refs))).indices]
        a=fg[cand][:,idx];b=fg[i]
        inter=a*b
        dif=(rgb[cand][:,idx]-rgb[i]).square().mean(-1,keepdim=True)
        align=(inter*(2-1.8*dif)).sum((2,3))/(a.square().sum((2,3))+b.square().sum()+1)
        align+=.1*sim[i,cand,None]-.009*shifts.norm(dim=1)
        best,off=align.max(1)
        k=best.topk(3).indices
        r=cand[k];p=idx[off[k]];rr=r[:,None]
        expected=hot[i].sum(-1,keepdim=True)
        valid=((sz[i]>0)&(sz[r]>0)).float()[:,:,None]
        delta=torch.cat([1-(pool[r]*pool[i]).sum(-1,keepdim=True),
            obs[r,:,:3]-obs[i,:,:3],(obs[r,:,3:6]-obs[i,:,3:6]).abs().mean(2,keepdim=True),
            (links[r]-links[i]).norm(dim=2,keepdim=True)/3],2)
        avg=(delta*valid).sum(0)/valid.sum(0).clamp_min(1)
        surrounding=graph[i]@avg
        structural=hot[i]@torch.cat([avg,surrounding,avg-surrounding,valid.mean(0),graph[i]@obs[i,:,:1]],1)
        # Find missing expected surfaces near their translated positions, not at their nearest match.
        rd=d[rr,p];rf=fg[rr,p]
        dist=1-(rd*d[i]).sum(-1,keepdim=True)
        near=(rd@d[i].T).view(3,1024,32,32)
        line=torch.arange(1024,device='cuda')
        local=1-F.max_pool2d(near,3,1,1).flatten(2)[:,line,line,None]
        raw=torch.cat([rf,rf-fg[i],dist*rf,local*rf,(rgb[rr,p]-rgb[i]).abs().mean(-1,keepdim=True)*rf,
                    conf[rr,p]-conf[i],(ids.flatten(1)[rr,p,None]>0).float()-fg[i]],2)
        base=torch.cat([fg[i],conf[i],tex[i].mean(1,keepdim=True),expected,expected*(1-fg[i]),
                        expected*(tint[i]-rgb[i]).abs().mean(1,keepdim=True)],1)
        x=torch.cat([base,raw.mean(0),raw.amin(0),raw[0],structural],1)
        yield row,x.T.reshape(-1,32,32),ids[i],angles[i],fit[i],r

def build(s):
    if s=='test':assert (Z/'locked.json').exists()
    _,rows=cases(s)
    with np.load(Z/(s+'-bank.npz')) as a:bank={k:gpu(a[k]) for k in a.files}
    out=[None]*len(rows)
    for cat in plan6[s]:
        keys=sorted({k for i,refs,_,c,_ in rows if cat==c for k in [i,*refs]})
        lookup={k:j for j,k in enumerate(keys)}
        qs=[(t,lookup[i],torch.tensor([lookup[r] for r in refs],device='cuda')) for t,(i,refs,_,c,_) in enumerate(rows) if c==cat]
        for t,x,ids,angle,v,r in match(cat,{k:b[keys] for k,b in bank.items()},qs):
            out[t]=(x,ids,angle,v,torch.tensor(keys,device='cuda')[r])
        print(s,cat,len(qs),flush=True)
    pack={name:torch.stack(vals).cpu().numpy() for name,vals in zip(['x','ids','angle','fit','refs'],zip(*out))}
    assert np.isfinite(pack['x']).all()
    np.savez(Z/f'{s}-match.npz',**pack)
if __name__=='__main__':
    setup()
    for s in ['train','dev']:build(s)
