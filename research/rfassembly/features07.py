"""07 evidence via one shared RF detector. compare07 mirrors locked 06 with optional CAD projection."""
from train06 import *
from detector07 import J,get07,opts
from generate import meshes
@torch.no_grad()
def compare07(cat,bank,queries,projection=None):
    f,d,conf,rgb,tex=[bank[k] for k in ('fg','desc','conf','rgb','texture')]
    rgb=rgb*gpu([.229,.224,.225])[None,:,None,None]+gpu([.485,.456,.406])[None,:,None,None]
    ids,col,adj,angles,fit=pose(cat,f,rgb) if projection is None else projection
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


@torch.no_grad()
def bank07(net,head,ims):
    orig=embed(net,ims)
    b=raw(net,ims);fg=head(b).sigmoid()
    weight=F.interpolate(fg,384,mode='bilinear',align_corners=False).permute(0,2,3,1).cpu().numpy()
    bg=[np.uint8(im*w+127*(1-w)) for w,im in zip(weight,ims)]
    d=raw(net,bg)
    return orig,dict(fg=fg[:,0],desc=F.normalize(d[:,:256],dim=1).half().float(),conf=d[:,256:258]/3,
                     rgb=b[:,258:261],texture=b[:,261:])
@torch.no_grad()
def features(cat,original,bank,queries,prior,projection=None):
    pairs=torch.stack([compare(original,i,refs.tolist())[0] for _,i,refs in queries])
    maps,logits=prior(pairs)
    more=F.interpolate(maps,32,mode='bilinear',align_corners=False)
    for j,(t,x,ids,angle,v,r) in enumerate(compare07(cat,bank,queries,projection)):
        yield t,torch.cat([x,more[j]]),logits[j],r
def store07(split,out,gt=None):
    xs,ps,pairs=zip(*out)
    x=torch.stack(xs)
    assert x.shape[1:]==(53,32,32) and torch.isfinite(x).all()
    np.savez(J/f'{split}.npz',x=x.cpu().numpy(),p=torch.stack(ps).cpu().numpy(),
             refs=torch.stack(pairs).cpu().numpy(),labels=np.array([]) if gt is None else gt)
    print('cached',split,len(xs),flush=True)
def cache_real(net,split):
    if split=='test':assert (J/'locked.json').exists()
    ims,rows=cases(split)
    orig,bank=bank07(net,fgload(),ims)
    prior=project('05')[0]
    out=[None]*len(rows)
    for cat in plan6[split]:
        keys=sorted({v for i,refs,_,c,_ in rows if cat==c for v in [i,*refs]})
        look={k:j for j,k in enumerate(keys)}
        queries=[(j,look[i],torch.tensor([look[r] for r in refs],device='cuda')) for j,(i,refs,_,c,_) in enumerate(rows) if cat==c]
        for j,x,p,r in features(cat,orig[keys],{k:v[keys] for k,v in bank.items()},queries,prior):
            actual=[keys[k] for k in r.tolist()]
            assert set(actual)<=set(rows[j][1]) and rows[j][0] not in actual
            out[j]=(x,p,torch.tensor(actual))
    store07(split,out)
def cache_cad(net):
    manifest=read(J/'cad.json')
    assert sha(J/'cad.npz')==manifest['data']
    prior=project('05')[0];fghead=fgload()
    out=[];gt=[]
    with np.load(J/'cad.npz') as f:
        normal,missing,refs,nids,refids=[f[k] for k in ('normal','fault','refs','nids','refids')]
    for offset in range(0,len(normal),12):
        imgs=[]
        for k in range(offset,min(offset+12,len(normal))):
            imgs.extend([normal[k],missing[k],*refs[k]])
        orig,bank=bank07(net,fghead,imgs)
        for j in range(len(imgs)//5):
            k=offset+j;sl=slice(5*j,5*j+5);record=manifest['rows'][k]
            key=record['key'];parts=meshes(key)[0]
            adj=gpu(graph([(v*125,t,col) for _,_,_,v,t,col in parts]))
            colors=gpu(np.vstack(([127,127,127],*[p[5] for p in parts])))/255
            # Both queries get the SAME intact ID pass. No removed ID or GT in the features.
            ids=gpu(np.stack([nids[k],nids[k],*refids[k]])[:,6::12,6::12].copy()).long()
            proj=(ids,colors,adj,gpu(np.zeros((5,3))),gpu(np.ones(5)))
            qs=[(u,u,torch.tensor([2,3,4],device='cuda')) for u in (0,1)]
            for u,x,p,r in features(key,orig[sl],{key1:v[sl] for key1,v in bank.items()},qs,prior,proj):
                out.append((x,p,r))
                mask=np.float32(nids[k]==record['target'])*u
                gt.append(cv2.resize(mask,(32,32),interpolation=cv2.INTER_AREA))
        if offset%36==0:print('CAD',offset,flush=True)
    store07('paired',out,np.stack(gt))
if __name__=='__main__':
    setup();net=get07()
    assert not (J/'locked.json').exists()
    for s in ['train','dev']:cache_real(net,s)
    cache_cad(net)
