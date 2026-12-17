"""Only admits paired evidence from one known assembly per retrieval. No error labels enter inference."""
from prepare05 import W
from train import *
from frames04 import V
cfg=read(A/'protocol05.json')
size=16
roots={'01':RUN,'03':P/'v02/corrected','04':V}
def load_rf(ver):
    root=roots[ver];f=read(root/'freeze.json');path=root/f['checkpoint']
    assert sha(path)==f['sha256'] and (ver!='04' or f['sha256']==cfg['parent'])
    return model(path)[0].eval()
@torch.no_grad()
def embed(net,images):
    out=[]
    def hook(m,x,y):out.append(y[0][0].tensors.float())
    h=net.backbone.register_forward_hook(hook)
    blocks=[]
    try:
        for j in range(0,len(images),6):
            x=normalize(images[j:j+6])
            with torch.autocast('cuda',dtype=torch.bfloat16):q=net(x)
            feat=F.normalize(F.avg_pool2d(out.pop(),2),dim=1)
            prob=q['pred_logits'].float().sigmoid()[:,:,0,None,None]
            masks=F.avg_pool2d(q['pred_masks'].float().sigmoid(),6)
            conf=(masks*prob).topk(2,dim=1).values
            rgb=F.avg_pool2d(x,24)
            blocks.append(torch.cat([feat,rgb,conf],1))
    finally:h.remove()
    return torch.cat(blocks).flatten(2).transpose(1,2).contiguous()
def cover(im,i):
    rng=np.random.default_rng(70881+i)
    x,y=rng.integers(155,229,2)
    m=np.zeros(im.shape[:2],np.uint8)
    pts=cv2.boxPoints(((float(x),float(y)),(float(rng.uniform(40,92)),float(rng.uniform(85,208))),float(rng.uniform(-80,80))))
    cv2.fillConvexPoly(m,np.int32(pts),255)
    if i%2:
        bg=cv2.resize(im[:65,:65],(384,384))
    else:
        bg=np.clip(rng.integers(35,225,3)+rng.normal(0,7,im.shape),0,255).astype('uint8')
    img=np.where(m[:,:,None]>0,bg,im)
    return img,m
def pixie():
    imgs=[]
    for name,_,digest in read(W/'pixie.json'):
        p=W/'pixie'/name;assert sha(p)==digest
        im=cv2.imread(str(p))[:,:,::-1]
        h,w=im.shape[:2];y=h//2;x=w//2;r=int(min(w,h)*.34)
        imgs.append(cv2.resize(im[y-r:y+r,x-r:x+r],(384,384),interpolation=cv2.INTER_AREA))
    rows=[]
    for k,errors in cfg['pixieGroups'].items():
        product,col=k.split('-')
        refs=[i for i,r in enumerate(read(W/'pixie.json')) if r[0].startswith('model'+product+'-color'+col+'-')]
        assert len(refs)==3
        # Fixed two references for a held-out normal and each mixed-defect query.
        for i in [refs[2],*errors]:
            rows.append((i,refs[:2],int(i in errors),product,None))
    return imgs,rows
def cases(split):
    if split=='pixie':return pixie()
    rows=[r for r in read(W/'mad.json')['records'] if r['split']==split]
    assert all(r['category'] in cfg[split] for r in rows)
    keys=sorted(set(q for r in rows for q in [r['index'],*r['refs']]))
    loc={k:i for i,k in enumerate(keys)}
    imgs=[cv2.imread(str(W/'frames'/f'{i}.png'))[:,:,::-1].copy() for i in keys]
    data=[]
    for r in rows:
        i=r['index'];refs=[loc[v] for v in r['refs']]
        assert loc[i] not in refs
        gt=cv2.imread(str(W/'frames'/f'{i}-gt.png'),0) if r['label'] else None
        data.append((loc[i],refs,r['label'],r['category'],gt))
        if not r['label']:
            covered,mask=cover(imgs[loc[i]],i)
            data.append((len(imgs),refs,2,r['category'],mask));imgs.append(covered)
    return imgs,data

@torch.no_grad()
def compare(bank,i,refs):
    # Match by whole image then by local surface. Use both directions, as a
    # missing surface may have no corresponding token in the query.
    q=bank[i];r=bank[refs]
    sim=(q[:,:256]*r[:,:,:256]).sum(-1).reshape(-1,16,16)[:,2:14,2:14].mean((1,2))
    ix=sim.topk(min(3,len(refs))).indices
    r=r[ix];n=len(r)
    t=torch.arange(16,device=q.device,dtype=q.dtype)
    coords=torch.stack(torch.meshgrid(t,t,indexing='ij'),-1).reshape(-1,2)
    distance=torch.cdist(coords,coords)
    corr=q[:,:256]@r[:,:,:256].transpose(-1,-2)
    local=corr-.032*distance[None]
    fw,fi=local.max(-1)
    bw,bi=local.max(-2)
    back=r.gather(1,fi[:,:,None].expand(-1,-1,r.shape[-1]))
    rgb=q[:,256:259];conf=q[:,259:]
    raw=torch.stack([1-fw,1-bw,1-corr.diagonal(dim1=-2,dim2=-1),
        (rgb-back[:,:,256:259]).abs().mean(2),(rgb-r[:,:,256:259]).abs().mean(2),
        back[:,:,259]-conf[:,0],r[:,:,259]-conf[bi,0],
        r[:,:,259]-conf[:,0],r[:,:,259],1-corr.max(-1).values,1-corr.max(-2).values],-1)
    evidence=torch.cat([raw.mean(0),raw[0],raw.amin(0),conf,rgb],1)
    novelty=(raw[:,:,0].mean(0)+raw[:,:,1].mean(0))*.5
    return evidence.T.reshape(-1,16,16),novelty.reshape(16,16),ix
def cache(net,ver,s):
    dest=W/f'{ver}-{s}.npz'
    if dest.exists():return
    if s in ('test','pixie'):assert (W/'locked.json').is_file()
    ims,rows=cases(s);bank=embed(net,ims)
    xs=[];gt=[];labels=[];groups=[];nov=[];pairs=[]
    for i,refs,y,cat,mask in rows:
        x,b,idx=compare(bank,i,refs)
        xs.append(x);nov.append(b);labels.append(y);groups.append(cat)
        pairs.append([i]+[refs[k] for k in idx.tolist()])
        m=np.zeros((16,16),np.float32) if mask is None else cv2.resize(mask.astype(np.float32),(16,16),interpolation=cv2.INTER_AREA)
        gt.append(m/max(.001,float(m.max())))
    np.savez(dest,x=torch.stack(xs).cpu().numpy(),nov=torch.stack(nov).cpu().numpy(),gt=gt,y=labels,group=groups,pairs=pairs)
    print(ver,s,len(rows),Counter(labels),flush=True)
def extract(parts):
    seed()
    for ver in ['04','01','03']:
        net=load_rf(ver)
        for s in parts:cache(net,ver,s)
        del net
if __name__=='__main__':extract(['train','dev'])
