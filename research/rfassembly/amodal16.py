"""Fine-tune the v15 segmentation heads. Visible support, a possible complete outline and an intervening object are distinct."""
from evidence16 import *
VAR16=['image','target']
class Occluded16(Prompt15):
    def __init__(self,conditional):
        super().__init__(conditional)
        # Mix neighboring and wider evidence without treating the nominal CAD as a visible image.
        self.detail16=nn.Sequential(unit15(44,32),unit15(32,32,2),unit15(32,24,3))
        self.mask16=nn.Sequential(unit15(24+20+3,24),nn.Conv2d(24,3,1))
        self.global16=nn.Conv2d(48,2,1)
    def forward(self,d,index):
        u=d['index'][index];col=d['color'][u].float()
        seed=d['unmodified'][u].float()
        edge=col-F.avg_pool2d(col,3,1,1,count_include_pad=False)
        native=self.native(torch.cat([col,edge*1.4,(seed-.5)*2,self.radius.expand(len(u),-1,-1,-1)],1))
        tok=d['token'][u].float();h=self.project(tok*16.)
        if self.query:
            target=d['request'][index]
            h=self.cross(h,tok,d['keys'][target],d['include'][target])
        h=self.body(h);z=self.pool(h)
        both=self.out(torch.cat([h,F.interpolate(z,32,mode='bilinear',align_corners=False)],1))
        local=torch.cat([both,native],1)
        init=self.combine(local)[:,0].float()
        global_mask=torch.cat([self.coarse(z),self.global16(z)],1).float()
        pred=self.mask16(torch.cat([self.detail16(local),both,F.interpolate(global_mask,96,mode='bilinear',align_corners=False)],1)).float()
        seen=init+.33*pred[:,0]
        # Independent full estimate. Does not force the visible or completed output to equal an intact guide.
        supplied=init.detach().clamp(-4,3)*.34+pred[:,1]
        return torch.stack([seen,supplied,pred[:,2]],1),global_mask
def restored16(key):
    m=Occluded16(key=='target')
    parent=hist15(key)
    file=TRAIN15/key/parent['best']['name']
    s=m.load_state_dict(load_file(str(file)),strict=False)
    assert not s.unexpected_keys and all(k.startswith(('detail16.','mask16.','global16.'))for k in s.missing_keys)
    return m.cuda()
def scores16(logits):
    a,b,c=logits.float().sigmoid().unbind(1)
    # Never pass the footprint probability as evidence for presence.
    return torch.stack([a,torch.maximum(b,a),c],1)
def objective16(net,d,idx):
    y=d['truth'][idx].float()/255.
    inputs={k:v for k,v in d.items()if k!='truth'}
    with torch.autocast('cuda',dtype=torch.bfloat16):
        z,small=net(inputs,idx)
    def loss(pred,y):
        p=pred.sigmoid()
        xy=(-1,-2);vol=y.sum(xy);positive=vol>.6
        bce=F.binary_cross_entropy_with_logits(pred,y,reduction='none')
        dice=1.-(2*(p*y).sum(xy)+1.)/(vol+p.sum(xy)+1.)
        screen=(bce*(1-y)).mean(xy)
        locate=(bce*y).sum(xy)/vol.clamp_min(1.)
        hard=F.relu(pred+.44)*(1-y)
        v=hard.flatten(2).topk(max(3,y.shape[-1]**2//26),2).values.mean(2)
        ll=(2.6*screen+.40*locate+positive*dice+.086*v)
        h=(y[:,1]-y[:,0]).clamp(0,1)
        area=h.sum(xy)
        miss=((bce[:,1]+.75*bce[:,0])*h).sum(xy)/area.clamp_min(1)
        contra=F.relu(p[:,0]-p[:,1]).mean(xy)
        w=ll.new_tensor([1.20,1.05,.39])[None,:]
        return (ll*w).sum(1).mean()+.115*(miss*(area>1)).mean()+1.2*contra.mean()
    return loss(z,y)+.235*loss(small,F.avg_pool2d(y,6))
@torch.no_grad()
def prediction16(net,d):
    net.eval();pack=[]
    inp={k:d[k]for k in ('index','request','token','unmodified','color','keys','include')}
    for ix in torch.arange(len(inp['index']),device='cuda').split(22):
        with torch.autocast('cuda',dtype=torch.bfloat16):r,_=net(inp,ix)
        pack.append(scores16(r))
    return torch.cat(pack)
def overlap16(p,t):
    hit=(p&t).sum((-1,-2))
    return (hit/(p|t).sum((-1,-2)).clamp_min(1.)).cpu().numpy()
@torch.no_grad()
def evaluation16(net,d,m):
    pred=prediction16(net,d)
    y=d['truth']>=128
    iou=overlap16(pred>=.5,y)
    untreated=overlap16(pred[:,0]>.5,y[:,1])
    hidden=(y[:,1]&~y[:,0]);remaining=hidden.sum((1,2)).cpu().numpy()
    added=(pred[:,1]>.5)&(pred[:,0]<=.5)
    guessed=overlap16(added,hidden)
    rows={}
    for k in np.unique(m['condition']):
        select=m['condition']==k
        aa=iou[select]
        row=dict(n=len(aa),visible=float(aa[:,0].mean()),outline=float(aa[:,1].mean()),
             occluder=float(aa[:,2].mean()),unfilled=float(untreated[select].mean()),hidden=float(guessed[select].mean()),
             visible_at75=int((aa[:,0]>=.75).sum()),outline_at75=int((aa[:,1]>=.75).sum()))
        if k=='switch':
            assert len(aa)%2==0
            row['both']=int(np.all(aa[:,0].reshape(-1,2)>.50,axis=1).sum());row['pairs']=len(aa)//2
        if k=='empty':row['over']=int(((pred[select,0]>.5).sum((1,2))>75).sum())
        rows[k]=row
    assert set(rows)=={'photo','rods','blocks','lobes','crowd','crowded_cover','switch','empty'}
    def rate(k,term):return rows[k][term]
    val=.25*rate('photo','visible')+.17*rate('crowd','visible')+.10*rate('switch','visible')
    for k in ('rods','blocks','lobes','crowded_cover'):
        val+=.12*(.60*rate(k,'outline')+.24*rate(k,'visible')+.16*rate(k,'hidden'))
    val-=.05*rows['empty']['over']/rows['empty']['n']
    return dict(dev=rows,utility=float(val),hidden_requests=int((remaining>15).sum()))
def step16():
    torch.set_num_threads(2);cv2.setNumThreads(1)
    data,meta=join16('dev')
    for k in VAR16:
        m=restored16(k).train()
        cost=objective16(m,data,torch.arange(20,device='cuda'))
        cost.backward()
        print(k,'initial',float(cost.detach()),sum(q.numel()for q in m.parameters()),'dev',evaluation16(m,data,meta)['utility'])
if __name__=='__main__':step16()
