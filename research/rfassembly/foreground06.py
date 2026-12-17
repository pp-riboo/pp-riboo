from train05 import *
from generate import R
Z=P/'v06'
Z.mkdir(exist_ok=True)
plan6=read(A/'protocol06.json')
def setup():
    seed()
    torch.manual_seed(plan6['seed'])
    assert read(V/'freeze.json')['sha256']==plan6['parent']
@torch.no_grad()
def raw(net,ims):
    parts=[];buffer=[]
    def tap(m,x,y):buffer.append(y[0][0].tensors.float())
    hook=net.backbone.register_forward_hook(tap)
    try:
        for i in range(0,len(ims),8):
            x=normalize(ims[i:i+8])
            with torch.autocast('cuda',dtype=torch.bfloat16):q=net(x)
            feat=F.normalize(buffer.pop(),dim=1)*16
            conf=q['pred_logits'].float().sigmoid()[:,:,0,None,None]
            p=F.avg_pool2d(q['pred_masks'].float().sigmoid(),3)*conf
            scores=p.topk(2,dim=1).values
            rgb=F.avg_pool2d(x,12)
            texture=(F.avg_pool2d(x*x,12)-rgb.square()).clamp_min(.00001).sqrt()
            parts.append(torch.cat([feat,scores*3,rgb,texture],1))
    finally:hook.remove()
    return torch.cat(parts)
def fghead():
    return nn.Sequential(nn.Conv2d(264,32,1),nn.BatchNorm2d(32),nn.GELU(),nn.Dropout2d(.12),
          nn.Conv2d(32,24,3,padding=1),nn.GELU(),nn.Conv2d(24,1,1)).cuda()
def manual(net,split):
    assert split!='test'
    folder=V/'data'/split
    rows=read(folder/'index.json')
    inp=[];gt=[]
    for row in rows:
        if row['kind'] not in ('manual','manual_aug'):continue
        f=folder/row['name']
        inp.append(cv2.imread(str(f)+'.jpg')[:,:,::-1].copy())
        gt.append(cv2.resize((cv2.imread(str(f)+'.png',0)>0).astype('float32'),(32,32),interpolation=cv2.INTER_AREA))
    return raw(net,inp),torch.tensor(np.stack(gt),device='cuda')[:,None]
def train():
    setup()
    assert not (Z/'foreground.json').exists()
    net=load_rf('04')
    x,y=manual(net,'train');u,v=manual(net,'dev')
    head=fghead();opt=torch.optim.AdamW(head.parameters(),lr=.002)
    best=-1;history=[]
    for ep in range(12):
        head.train()
        for idx in torch.randperm(len(x),device='cuda').split(16):
            p=head(x[idx]);q=y[idx];h=p.sigmoid()
            loss=F.binary_cross_entropy_with_logits(p,q)+1-(2*(h*q).sum()+1)/((h+q).sum()+1)
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        with torch.no_grad():
            p=head.eval()(u).sigmoid()>.5;t=v>.5
            iou=(p&t).sum().item()/(p|t).sum().item()
        history.append(iou)
        if iou>best:
            best=iou;save_file(head.state_dict(),str(Z/'foreground.safetensors'))
    save(Z/'foreground.json',dict(train=len(x),dev=len(u),history=history,sha=sha(Z/'foreground.safetensors')))
    print('foreground',len(x),len(u),best,flush=True)
def fgload():
    path=Z/'foreground.safetensors'
    assert sha(path)==read(Z/'foreground.json')['sha']
    head=fghead()
    head.load_state_dict(load_file(str(path)))
    return head.eval()
def extract(net,head,s):
    if s=='test':assert (Z/'locked.json').exists()
    ims,rows=cases(s)
    with torch.no_grad():
        b=raw(net,ims)
        fg=head(b).sigmoid()
        # Neutralize background before recomputing RF descriptors, keeping soft edges.
        weight=F.interpolate(fg,384,mode='bilinear',align_corners=False).permute(0,2,3,1).cpu().numpy()
        obj=[np.uint8(im*w+127*(1-w)) for w,im in zip(weight,ims)]
        d=raw(net,obj)
        np.savez(Z/(s+'-bank.npz'),fg=fg[:,0].cpu().numpy(),desc=F.normalize(d[:,:256],dim=1).cpu().half().numpy(),
                conf=(d[:,256:258]/3).cpu().numpy(),rgb=(b[:,258:261]).cpu().numpy(),texture=b[:,261:].cpu().numpy())
    print('bank',s,len(ims),flush=True)
if __name__=='__main__':
    if not (Z/'foreground.json').exists():train()
    setup();net=load_rf('04');head=fgload()
    for s in ('train','dev'):extract(net,head,s)
