"""Cross-view positive curriculum, shared internal DINOv2, and guarded replay."""
from scores26 import *
from fit20 import training_data20,stampweights20
from distance20 import train_aug20
import copy
ROUNDS26=3
ANCHORS26=24
BACK26=16
EXTRAS26=8
SEGFREQ26=4
STEP26=4
CONF26=dict(epochs=ROUNDS26,first=ANCHORS26,extra=EXTRAS26,loose=BACK26,mask_every=SEGFREQ26,mask_batch=STEP26,
  rates=dict(identity=.00039,dino=.0000035,projection=.000032,segment=.000024),
  mask_scale=.075,seed=SEED26,
  features='Observations and same-view unoccluded renderings, different domains of each old image or generated loose replay. Includes 3D extent prediction and internal feature anchoring against a frozen copy of the same prior. No user inputs. No test labels.',
  isolation='Both arms start from 25, receive identical batches and update the native mask/box branch plus an expanded 694-way identity head. Joint additionally changes the last three internal DINOv2 blocks, final normalization and feature projection. No external classifier or learned fusion.')
def shape26():
    raw=[]
    for k in list26('train'):
        v,_=model26(k)
        d=np.sort(np.ptp(v.astype('d'),axis=0)).clip(.025)
        raw.append([np.log(d[0]/d[2]),np.log(d[1]/d[2]),np.log(d[2])])
    x=np.float32(raw)
    return torch.as_tensor((x-x[:256].mean(0))/x[:256].std(0).clip(.01),device='cuda')
def training26():
    photos,notes=loaded_pairs26('train','mobile')
    cad,tags=loaded_pairs26('train','context')
    images=torch.empty((len(photos)+len(cad),3,CUT26,CUT26),dtype=torch.uint8,device='cuda')
    images[:len(photos)].copy_(torch.from_numpy(photos));images[len(photos):].copy_(torch.from_numpy(cad))
    del photos,cad
    ix={x:i for i,x in enumerate(list26('train'))}
    allpairs=notes+tags
    y=torch.as_tensor([ix[t['symbol']]for t in allpairs],device='cuda')
    q=torch.as_tensor([min(1.,.50+t['observed_fraction'])for t in allpairs],device='cuda')
    previous,label,domains=training_data20()
    more,other=more26()
    memory=torch.cat([previous,torch.from_numpy(more).cuda()])
    del previous,more
    return NS(anchor=images,labels=y,confidence=q,real=len(notes),replay=memory,depth=shape26(),
              yold=torch.cat([label.cuda(),torch.from_numpy(other).cuda()]),augmented=other.shape[0])
def schedule26(d):
    n=len(d.labels);Y=d.labels.cpu().numpy()
    assert n==50054 and len(d.replay)==75342
    replay=np.random.default_rng(SEED26+73).permutation(len(d.replay))
    sets=[];dev=[];full=[]
    nsteps=math.ceil(n/ANCHORS26)
    old=np.resize(replay,ROUNDS26*nsteps*BACK26).reshape(ROUNDS26,nsteps,BACK26)
    for j in range(ROUNDS26):
        rng=np.random.default_rng(SEED26+821+j)
        primary=np.resize(rng.permutation(n),nsteps*ANCHORS26).reshape(-1,ANCHORS26)
        extra=[]
        for start,end in [(0,d.real),(d.real,n)]:
            classes=Y[start:end];freq=np.bincount(classes)
            weight=np.power(freq[classes],-.86)
            extra.append(start+rng.choice(len(classes),(nsteps,EXTRAS26//2),p=weight/weight.sum()))
        sel=np.concatenate([primary,*extra],axis=1)
        assert len(np.unique(sel))==n
        full.extend(old[j].ravel().tolist())
        signature=hashlib.sha256(sel.astype('<i4').tobytes()+old[j].astype('<i4').tobytes()).hexdigest()
        stats=dict(order=signature,steps=nsteps,unique_pairs=n,real_visits=int((sel<d.real).sum()),
              total_pairs=int(sel.size),loose_visits=int(old[j].size))
        dev.append(stats)
        sets.append((torch.from_numpy(sel).cuda(),torch.from_numpy(old[j]).cuda()))
    assert len(set(full))==len(d.replay)
    assert len(torch.unique(torch.cat([d.labels,d.yold])))==694
    return sets,dev
def new_model26(arm):
    assert arm in ('frozen','joint')
    wrapper,old=load25()
    torch.manual_seed(SEED26)
    top=Identity20(len(list26('train'))).cuda()
    state=old.state_dict()
    table=state.pop('codebook');gaps=top.load_state_dict(state,strict=False)
    assert gaps.missing_keys==['codebook']and not gaps.unexpected_keys
    with torch.no_grad():top.codebook[:len(table)].copy_(table)
    parts=optimizer_groups(wrapper.net,top,arm=='joint')
    segment=[]
    for name,value in wrapper.net.named_parameters():
        if not name.startswith('backbone.'):
            value.requires_grad_(True);segment.append(value)
    assert sum(t.numel()for t in segment)==7827529
    groups={'identity':parts[0],'segment':segment}
    if arm=='joint':groups.update(dino=parts[1],projection=parts[2])
    assert len({id(w)for group in groups.values()for w in group})==sum(map(len,groups.values()))
    return wrapper,top,groups
def paired_pixels26(x):
    n=x.shape[0]
    gray=x[:,0].float()/255.
    seg=x[:,1].float()/255.
    mate=x[:,2].float()/255.
    r=torch.rand((20,n),device=x.device)
    # Approximate the ragged, shifted masks produced by the camera at small scales.
    fg=maxpool=F.max_pool2d(seg[:,None],5,1,2)[:,0]
    eroded=-F.max_pool2d(-seg[:,None],5,1,2)[:,0]
    mask=torch.where((r[0]<.17)[:,None,None],fg,torch.where((r[0]>.84)[:,None,None],eroded,seg))
    b=((r[1]*.37+.56)[:,None,None]);k=torch.where(r[2]<.49,.0,.67+r[3]*.33)
    weak=1.-(1.-mask)*k[:,None,None]
    gray=gray*weak+b*(1.-weak)
    # In-plane rotations are shared. Residual roll, scale, shift, partial mask and lighting vary.
    alpha=r[4]*math.tau
    theta=torch.cat([alpha,alpha+(r[5]-.5)*.52])
    u=torch.cos(theta);v=torch.sin(theta)
    z=torch.rand((11,2*n),device=x.device)
    zoom=.84+.31*z[0]
    sx=zoom*(.96+.08*z[1])
    aff=torch.stack([sx*u,-zoom*v,(z[2]-.5)*.16,sx*v,zoom*u,(z[3]-.5)*.16],1).view(-1,2,3)
    grid=F.affine_grid(aff,(2*n,1,192,192),align_corners=False)
    both=F.grid_sample(torch.cat([gray,mate])[:,None],grid,padding_mode='border',align_corners=False)
    blur=F.avg_pool2d(both,5,1,2,count_include_pad=False)
    z=z[:,:,None,None,None]
    both=both+torch.where(z[4]<.38,z[5]*.83,-.48*z[5])*(blur-both)
    both=(both-.5)*(.62+.74*z[6])+.35+.32*z[7]+torch.randn_like(both)*(.026*z[8])
    both+=F.interpolate(torch.randn(2*n,1,3,3,device=x.device),(192,192),mode='bilinear',align_corners=False)*(.07*z[9])
    return both.clamp(0.,1.)
def normalize26(x):
    y=stretch20(x)
    return (y-y.new_tensor([.485,.456,.406])[None,:,None,None])/y.new_tensor([.229,.224,.225])[None,:,None,None]
def moments26(d,sel,back):
    pix=paired_pixels26(d.anchor[sel])
    old=train_aug20(d.replay[back][:,None].float()/255.)
    pixels=normalize26(torch.cat([pix,old]))
    y=torch.cat([d.labels[sel],d.labels[sel],d.yold[back]])
    weights=torch.cat([d.confidence[sel],torch.ones(len(sel)+len(back),device='cuda')])
    return pixels,y,weights
def identification26(wrapper,head,teacher,pixels,truth,weights,dims):
    n=ANCHORS26+EXTRAS26
    with torch.no_grad():
        old=teacher(pixels[2*n:])
    features=wrapper(pixels)
    out=head(features)
    val=out['value']
    # Supervised contrastive loss. Do not invent a positive for a class with a single sample.
    same=truth[:,None]==truth[None,:];diag=torch.eye(len(val),device=val.device,dtype=torch.bool)
    shared=same&~diag
    scores=(val@val.T/.083).masked_fill(diag,-1.e3)
    nn0=shared.sum(1)
    pos=-(scores.log_softmax(1)*shared).sum(1)/nn0.clamp(min=1)
    sup=(pos*weights).sum()/((nn0>0)*weights).sum().clamp_min(1)
    ce=(F.cross_entropy(24.*out['cls'],truth,reduction='none',label_smoothing=.018)*weights).mean()
    prior=F.smooth_l1_loss(out['geometry'],dims[truth],beta=.50)
    pair=(1.-(val[:n]*val[n:2*n]).sum(-1))*weights[:n]
    # A teacher is one detached copy of the same pre-update backbone. It is discarded after fitting.
    consistency=torch.stack([(1.-(unit20(a[2*n:])*unit20(b)).sum(1)).mean()for a,b in zip(features[:2],old[:2])]).mean()
    obj=.64*ce+.30*sup+.14*prior+.27*pair.mean()+.70*consistency
    summary=torch.stack([obj.detach(),ce.detach(),sup.detach(),prior.detach(),pair.mean().detach(),consistency.detach(),
        (out['cls'][:n].argmax(1)==truth[:n]).float().mean().detach()])
    return obj,summary
def make_literal26(arm):
    model,head,groups=new_model26(arm)
    reference,_=load25();reference.net.requires_grad_(False).eval()
    tmp,criterion=rf21.model(START21/'detector.safetensors');del tmp
    return model,head,groups,reference,Sparse25(criterion)
def mask_step26(net,criterion,inputs):
    net.train()
    for module in net.modules():
        if isinstance(module,nn.modules.batchnorm._BatchNorm):module.eval()
    net.backbone.eval()
    x,y,unknown=batch25(inputs)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        pred=net(x)
        value,_=criterion(pred,y,unknown)
    return value
def demonstration26():
    seed25(SEED26)
    model,head,groups,reference,crit=make_literal26('joint')
    print('parameter groups',[(k,len(v),sum(p.numel()for p in v))for k,v in groups.items()])
    d=training26();splits,rec=schedule26(d)
    print('ready',rec[0])
    a,b=splits[0]
    xx,y,w=moments26(d,a[0],b[0])
    model.net.eval();head.train()
    value,detail=identification26(model,head,reference,xx,y,w,d.depth)
    value.backward()
    assert all(t.grad is None for t in groups['segment'])
    a=[cad_example25(j,np.random.default_rng(j))for j in range(STEP26)]
    loss=mask_step26(model.net,crit,a)
    (CONF26['mask_scale']*loss).backward()
    print(detail.tolist(),float(loss.detach()),round(torch.cuda.max_memory_allocated()/2**30,2),'GB')
    for k,params in groups.items():
        assert all(p.grad is not None and torch.isfinite(p.grad).all()for p in params)
        print(k,len(params),sum(bool(t.grad.abs().max()>0)for t in params))
if __name__=='__main__':demonstration26()
