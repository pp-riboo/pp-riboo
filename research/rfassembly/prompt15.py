"""Feature-conditioned target segmentation: every spatial query can attend to all legal CAD views."""
from features15 import *
from safetensors.torch import save_file,load_file
from torch import nn
TRAIN15=S15/'fit'
METHOD15=['image','target']
def join15(split):
    seqs=entities15(split)
    photos=[];truth=[];keys=[];included=[];meta=[];offset=0
    for i,(source,n)in enumerate(seqs):
        q=bundle15(split,i)
        keys.append(q.pop('keys'));included.append(q.pop('include'))
        count=len(q['color'])
        if split=='test':
            r=dict(target=np.full(count,i,'i'),source=np.arange(count),kind=np.array(['photo']*count))
        else:
            r=load_scene15(split,i)
            assert count==len(r['images'])
            truth.append(r['mask'])
        photos.append(q)
        meta.extend([(s+offset,origin,source,k,i)for s,origin,k in zip(r['source'],r['target'],r['kind'],strict=True)])
        offset+=count
    index,query,sources,kinds,codes=zip(*meta)
    fill=lambda x:torch.as_tensor(x,device='cuda')
    d={k:fill(np.concatenate([r[k]for r in photos],0))for k in photos[0]}
    d.update(index=fill(np.int64(index)),request=fill(np.int64(query)),keys=fill(np.stack(keys)),include=fill(np.stack(included)))
    if truth:d.update(mask=fill(np.concatenate(truth)))
    return d,dict(domain=np.array(sources),condition=np.array(kinds),group=np.int32(codes))
def unit15(m,n,dilate=1):
    return nn.Sequential(nn.Conv2d(m,n,3,padding=dilate,dilation=dilate,bias=False),nn.GroupNorm(8,n),nn.SiLU())
class Prompt15(nn.Module):
    def __init__(self,query):
        super().__init__()
        self.query=query
        g=(torch.arange(96).float()+.5)/48-1.
        radius=(g[:,None]**2+g[None,:]**2).sqrt()
        self.register_buffer('radius',radius[None,None])
        self.project=nn.Sequential(nn.Conv2d(256,96,1,bias=False),nn.GroupNorm(8,96),nn.SiLU(),nn.Dropout2d(.065),
                nn.Conv2d(96,48,1),nn.SiLU())
        if query:
            self.ask=nn.Conv2d(48,48,1)
            self.answer=nn.Linear(256,48)
            self.keyval=nn.Linear(256,32,bias=False)
            self.contrast=nn.Sequential(nn.Conv2d(48+32+8,40,1,bias=False),nn.GroupNorm(8,40),nn.SiLU(),
                unit15(40,32))
        self.body=nn.Sequential(unit15(48+(32 if query else 0),64),unit15(64,64))
        self.pool=nn.Sequential(nn.AvgPool2d(2),unit15(64,64),unit15(64,64,2),nn.Dropout2d(.07),unit15(64,48,3))
        self.out=nn.Sequential(unit15(64+48,48),nn.Conv2d(48,20*9,3,padding=1),nn.PixelShuffle(3))
        self.native=nn.Sequential(unit15(8,24),unit15(24,24))
        self.combine=nn.Sequential(unit15(20+24,32),unit15(32,24),nn.Conv2d(24,1,1))
        self.coarse=nn.Conv2d(48,1,1)
    def cross(self,h,token,bank,valid):
        # Attend to local surface patches, not to a label or a filename. Preserve the two view axes for pooling.
        B,V,P,_=bank.shape
        q=F.normalize(self.ask(h).flatten(2).transpose(1,2).float(),dim=2)
        keys=bank.reshape(B,V*P,-1).float()
        k=F.normalize(self.answer(keys*16).float(),dim=2)
        val=self.keyval(keys*16)
        # Fast matrix product over all 18*64 reference patches per spatial query.
        a=(q@k.transpose(1,2))
        a=a.masked_fill(~valid.flatten(1)[:,None,:],-2.)
        w=(a*14).softmax(2)
        read=(w@val).transpose(1,2).reshape(B,32,32,32)
        same=(token.flatten(2).transpose(1,2)@keys.transpose(1,2)).masked_fill(~valid.flatten(1)[:,None,:],-2.)
        def summary(d):
            best=d.view(B,-1,V,P).amax(3)
            high=best.amax(2)
            avg=best.mean(2)
            mag=F.relu(best-avg[:,:,None]).mean(2)
            diff=high-high.mean(1,keepdim=True)
            return torch.stack([high,avg,mag,diff],1).view(B,4,32,32)
        extra=torch.cat([summary(a),summary(same)],1)
        match=self.contrast(torch.cat([h,read,extra*6.],1))
        return torch.cat([h,match],1)
    def forward(self,d,index,request=None):
        u=d['index'][index]
        col=d['color'][u].float();seed=d['unmodified'][u].float()
        edge=col-F.avg_pool2d(col,3,1,1,count_include_pad=False)
        native=self.native(torch.cat([col,edge*1.4,(seed-.5)*2,self.radius.expand(len(u),-1,-1,-1)],1))
        tok=d['token'][u].float()
        h=self.project(tok*16.)
        if self.query:
            target=d['request'][index]if request is None else request
            h=self.cross(h,tok,d['keys'][target],d['include'][target])
        h=self.body(h)
        z=self.pool(h)
        both=self.out(torch.cat([h,F.interpolate(z,32,mode='bilinear',align_corners=False)],1))
        fg=self.combine(torch.cat([both,native],1))[:,0].float()
        return fg,self.coarse(z)[:,0].float()
def supervised15(net,d,index):
    mask=d['mask'][index].float()/255.
    with torch.autocast('cuda',dtype=torch.bfloat16):
        fg,sm=net(d,index)
    def penalty(logit,truth):
        vol=truth.sum((1,2))
        positive=vol>.5
        area=vol.clamp_min(1.)
        bce=F.binary_cross_entropy_with_logits(logit,truth,reduction='none')
        p=logit.sigmoid()
        dice=1.-(2*(p*truth).sum((1,2))+1.)/(vol+p.sum((1,2))+1.)
        avoid=((1.-truth)*bce).mean((1,2))
        raise_mask=(truth*bce).sum((1,2))/area
        hard=F.relu(logit+.65)*(1.-truth)
        v=hard.flatten(1).topk(max(2,truth.shape[-1]**2//32),1).values.mean(1)
        return (2.75*avoid+.36*raise_mask+dice*positive+.115*v).mean()
    return penalty(fg,mask)+.28*penalty(sm,F.avg_pool2d(mask[:,None],6)[:,0])
def count15(mask,y,meta):
    eps=1.e-7
    prediction=mask>.50;data=y>127
    sz=lambda b:b.sum((1,2)).float()
    hit=sz(data&prediction)
    n=sz(data);m=sz(prediction)
    iou=hit/(n+m-hit).clamp_min(1.)
    recall=hit/n.clamp_min(1.)
    precision=hit/m.clamp_min(1.)
    total={'foreground_iou':iou.cpu().numpy(),'precision':precision.cpu().numpy(),'recall':recall.cpu().numpy(),'occupied':m.cpu().numpy()}
    r={}
    for group in np.unique(meta['domain']):
        sel=meta['domain']==group
        for typ in np.unique(meta['condition'][sel]):
            ix=sel&(meta['condition']==typ)
            tag=group+'_'+typ
            if typ=='empty':
                r[tag]=dict(n=int(ix.sum()),area=float(total['occupied'][ix].mean()/9216.),over=int((total['occupied'][ix]>75).sum()))
            else:
                r[tag]=dict(n=int(ix.sum()),iou=float(total['foreground_iou'][ix].mean()),
                   below=int((total['foreground_iou'][ix]<.5).sum()),
                   recall=float(total['recall'][ix].mean()),precision=float(total['precision'][ix].mean()))
                if typ=='switch':
                    block=total['foreground_iou'][ix].reshape(-1,2)
                    r[tag].update(both=int((block>.5).all(1).sum()),pairs=len(block))
    return r
@torch.no_grad()
def predict15(h,d):
    if isinstance(h,str):return d[h][d['index'],0].float()
    h.eval();out=[]
    for i in torch.arange(len(d['index']),device='cuda').split(20):
        with torch.autocast('cuda',dtype=torch.bfloat16):fg,_=h(d,i)
        out.append(fg.sigmoid())
    return torch.cat(out)
def rate15(r):
    total=sum(w*r[k]['iou']for k,w in [('scan_photo',.26),('scan_markers',.15),('scan_messy',.08),('scan_switch',.14),
        ('omr_markers',.14),('omr_messy',.08),('omr_clean',.05),('omr_switch',.10)])
    cost=sum(r[k]['over']/r[k]['n']for k in ('scan_empty','omr_empty'))
    return total-.035*cost
def test15():
    torch.set_num_threads(2);cv2.setNumThreads(1)
    d,m=join15('dev')
    for name in ['previous','special','unmodified']:
        scores=count15(predict15(name,d),d['mask'],m)
        print('dev',name,round(rate15(scores),4),[(k,round(v['iou'],3))for k,v in scores.items()if 'iou'in v],flush=True)
    for mode in METHOD15:
        net=Prompt15(mode=='target').cuda().train()
        loss=supervised15(net,d,torch.arange(24,device='cuda'))
        loss.backward()
        assert all(x.grad is not None and torch.isfinite(x.grad).all()for x in net.parameters())
        print(mode,'ready',sum(q.numel()for q in net.parameters()),round(loss.item(),4),flush=True)
if __name__=='__main__':test15()
