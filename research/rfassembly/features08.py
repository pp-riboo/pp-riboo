"""Category-independent reference bank for RF/DINOv2. Only query and intact reference RGB enter evidence."""
from features07 import bank07,fgload,setup,gpu,coords,cases,plan6,project,compare
from detector08 import *
def add_photos(s):
    if s=='train':categories=['Bear','Puppy','Turtle']
    elif s=='dev':categories=['Whale']
    else:raise ValueError()
    imgs,meta=extra(categories);rows=[]
    for cat in categories:
        normal=[k for k,(c,b,h) in enumerate(meta) if c==cat and b=='train']
        queries=[k for k,(c,b,h) in enumerate(meta) if c==cat and b=='test']
        queries+=normal[:10] if s=='dev' else normal
        for k in queries:rows.append((k,[v for v in normal if v!=k],0,cat,None))
    return imgs,rows
def evidence(bank,i,refs):
    # Coarse match by translated foreground overlap and colour (not by background).
    f,d,rgb,det=[bank[k] for k in ('fg','desc','rgb','conf')]
    use=torch.tensor(refs,device='cuda')
    weight=f.flatten(1)
    edits=weight[use]
    q=weight[i]
    xy=coords(32).reshape(-1,2)
    shifts=gpu([[x,y] for x in range(-2,3) for y in range(-2,3)])
    pos=(xy[None]+15.5+shifts[:,None]).long().clamp(0,31)
    idx=pos[:,:,1]*32+pos[:,:,0]
    a=edits[:,idx];joint=a*q
    pix=rgb.flatten(2).transpose(1,2)
    cost=(pix[use][:,idx]-pix[i]).abs().mean(-1).clamp(max=2)
    val=(joint*(2-.36*cost)).sum(-1)/(a.square().sum(-1)+q.square().sum()+.01)-.006*shifts.norm(dim=-1)
    m,best=val.max(1)
    picked=m.topk(min(5,len(refs))).indices
    r=use[picked];p=idx[best[picked]]
    # Query coordinates are fixed. Pool support from local neighbourhoods and the whole foreground.
    desc=d.flatten(2).transpose(1,2)
    s=desc[r[:,None],p]
    t=desc[i]
    ref=weight[r[:,None],p]
    same=(s*t).sum(-1)
    sim=s@t.T
    line=torch.arange(1024,device='cuda')
    def near(mat,k):
        return F.max_pool2d(mat.reshape(len(r),1024,32,32),k,1,k//2).flatten(2)[:,line,line]
    fw=near(sim,3);rev=near(sim.transpose(1,2),3)
    normal_bank=(sim-.22*(1-ref[:,:,None])).max(1).values
    observed=(sim-.22*(1-q)).max(2).values
    conf=det[:,0].flatten(1)
    cr=conf[r[:,None],p];cq=conf[i]
    delta=(pix[r[:,None],p]-pix[i]).abs().mean(2)
    diff=ref-q
    # No raw RGB, CAD class, absolute pose, teacher logits, labels or IDs in the learner.
    broad=torch.maximum(ref,q)
    ch=torch.stack([diff,diff.relu(),diff.neg().relu(),(cr-cq)*ref,(1-fw)*ref,
        (1-rev)*q,(1-observed)*ref,(1-normal_bank)*q,(1-same)*broad,
        delta.clamp(max=2)*ref,ref*(1-q)*(1-fw),ref*observed*(1-fw),broad*(fw-same)],1)
    local=torch.cat([ch.mean(0),ch[:min(2,len(r))].mean(0),ch.amin(0),ch.std(0,unbiased=False)],0)
    # Remove image-wide residuals caused by a globally poor camera match.
    bg=broad.mean(0)
    base=(local*bg).sum(-1,keepdim=True)/bg.sum().clamp_min(1)
    centered=(local-base)*bg
    return torch.cat([local[:13],centered,bg[None]],0).view(-1,32,32)
@torch.no_grad()
def encode(net,ims,rows):
    orig,bank=bank07(net,fgload(),ims)
    pr=project('05')[0]
    xs=[];gate=[]
    for i,refs,*_ in rows:
        assert i not in refs and len(refs)>=2
        xs.append(evidence(bank,i,refs))
        gate.append(compare(orig,i,refs)[0])
    _,p=pr(torch.stack(gate))
    x=torch.stack(xs);assert torch.isfinite(x).all()
    return x.cpu().numpy(),(p.argmax(1)==2).cpu().numpy()
def pack(net,split,ims,rows):
    x,c=encode(net,ims,rows)
    gt=[];cats=[];y=[]
    for i,refs,label,cat,mask in rows:
        z=np.zeros((32,32),np.float32)
        if label==1 and mask is not None:z=cv2.resize(mask.astype('f'),(32,32),interpolation=3)
        gt.append(z/max(.001,z.max()));cats.append(cat);y.append(label)
    np.savez(J/f'{split}.npz',x=x.astype('f2'),c=c,g=gt,y=y,cat=cats)
    print(split,len(x),Counter(y),'retake',int(c.sum()),flush=True)
def build(net,s):
    if s=='test':assert (J/'locked.json').exists()
    pack(net,s,*cases(s))
    if s!='test':pack(net,s+'plus',*add_photos(s))
if __name__=='__main__':
    setup()
    assert not (J/'locked.json').exists()
    net=get08()
    for s in ['train','dev']:build(net,s)
