"""Dense prompted part representation learned against the same 286 fixed LDraw reference embeddings."""
from pixels68 import *
from target67 import torch,nn,F,Body28,branch28,latest28,digest28,seed25,raw28,blocks28,standard28,safebytes,load_file
from find54 import catalog54
from dense28 import plane28
RUN=D/'trained'
GROUPS=('camera','manual','cad')
PLAN=dict(epochs=8,batch=16,seed=681071,lr=.00084,choose='0.37 manual top1 + .18 camera top1 + .18 OMR top1 + .09 manual top3 + .09 camera top3 + .09 OMR top3. First maximum.',
    description='Fit only feature adapter, pixel-to-3D and foreground outputs, shared RF and DINO frozen. Pre-compute normalized CAD prototypes from 96 views; 286 common symbols. Mask unsupported pixels. Supervise smaller instance regions. Evaluation click closest to maximum interior distance. No labels or product steps passed as queries.',automatic=False)
def setup():
    torch.set_num_threads(2);cv2.setNumThreads(1);seed25(PLAN['seed'])
def config():
    return dict(plan=PLAN,reference=filehash(P/'v54/reference.safetensors'),source=src('pointmodel68','pixels68','dense28'),
        data={z:{g:filehash(B/z/(g+'.json'))for g in GROUPS} for z in ['train','dev']})
class Parts68(nn.Module):
    def __init__(self):
        super().__init__()
        self.reduce=nn.Sequential(branch28(1024,144,1),Body28(144),Body28(144))
        self.up=nn.Sequential(nn.Conv2d(144,432,1),nn.PixelShuffle(3),nn.GroupNorm(8,48),nn.SiLU())
        self.pixels=nn.Sequential(branch28(3,24,5,2),branch28(24,40,3,2),Body28(40))
        self.connect=nn.Sequential(branch28(88,96),Body28(96),Body28(96),Body28(96))
        self.aux=nn.Conv2d(96,2,1)
        self.project=nn.Sequential(nn.Linear(96,320),nn.LayerNorm(320),nn.GELU(),nn.Linear(320,256))
        bank=catalog54().common.float()
        assert bank.shape==(286,96,256)
        q=F.normalize(bank-bank.mean((0,1),keepdim=True),dim=-1)
        self.register_buffer('centers',F.normalize(q.mean(1),dim=-1))
        self.delta=nn.Parameter(torch.zeros_like(self.centers))
    def layer(self,net,rgb):
        x=standard28(rgb)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            a=blocks28(net,x)
            y=self.connect(torch.cat((self.up(self.reduce(a)),self.pixels(x)),1))
            logits=self.aux(y)
        return y.float(),logits.float()
    def classes(self,values):
        dictionary=F.normalize(self.centers+self.delta,dim=1)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            em=self.project(values)
        return 23.*(F.normalize(em.float(),dim=-1)@dictionary.T)
def array68(data):
    rgb,ids,tab=[torch.as_tensor(np.stack(s),device='cuda')for s in zip(*data,strict=True)]
    return rgb.permute(0,3,1,2).float()/255.,ids.float(),tab.long()
def augment(data):
    x,ids,table=array68(data);n=len(data)
    v=torch.rand(24,n,device='cuda')
    # Select only a training instance for spatial augmentation, never pass that selection to inference.
    t=plane28(384)[None];valid=(ids>0)
    mass=valid.float().reshape(n,-1)+.000008
    anchor=torch.multinomial(mass,1).flatten()
    center=torch.stack([(anchor%384+.5)/192-1,(anchor//384+.5)/192-1],1)
    close=v[0]<.54
    offset=torch.where(close[:,None],center+(v[1:3].T-.5)*.19,(v[3:5].T-.5)*.22)
    scale=torch.where(close,.19+.57*v[5],.83+.40*v[6])
    tilt=(v[7]-.5)*torch.where(v[8]<.28,math.tau,.66)
    c,s=tilt.cos(),tilt.sin();flip=torch.where(v[9]<.5,-1.,1.)
    m=torch.stack([flip*c,-s,flip*s,c],1).reshape(n,2,2)*scale[:,None,None]
    pos=t.reshape(1,-1,2)@m+offset[:,None]
    pos=pos.reshape(n,384,384,2)
    rgb=F.grid_sample(x,pos,align_corners=False)
    owner=F.grid_sample(ids[:,None],pos[:,2::4,2::4],mode='nearest',align_corners=False)[:,0].long()
    v=v[:,:,None,None,None]
    gray=rgb.mean(1,keepdim=True);tone=.78+.50*v[10]
    rgb=torch.where(v[11]<.14,gray,rgb)
    smooth=F.avg_pool2d(rgb,5,1,2,count_include_pad=False)
    rgb=rgb+(smooth-rgb)*(v[12]*1.12-.34)
    rgb=(rgb-.43)*tone+.33+.20*v[13]
    rgb=rgb*(.84+.33*v[14:17].permute(1,0,2,3,4).squeeze(2))
    rgb=rgb+torch.randn_like(rgb)*(.034*v[18])
    return rgb.clip(0,1),owner,table
def loss68(branch,net,batch):
    rgb,ids,table=augment(batch)
    n=len(batch)
    z,fg=branch.layer(net,rgb)
    flat=ids.flatten(1);label=table.gather(1,flat)
    area=torch.zeros(n,512,device='cuda').scatter_add_(1,flat,torch.ones_like(flat,dtype=torch.float))
    # Emphasize small and less frequent visible pieces within each frame without overwhelming large pieces.
    weights=(label>=2).float()*area.gather(1,flat).clamp_min(1.).pow(-.73)
    idx=torch.multinomial(weights+1.e-8,312,replacement=True)
    subset=label.gather(1,idx)
    value=z.flatten(2).transpose(1,2)[torch.arange(n,device='cuda')[:,None],idx]
    scores=branch.classes(value.flatten(0,1))
    ce=F.cross_entropy(scores,(subset.flatten()-2).clamp_min(-1),ignore_index=-1,reduction='none',label_smoothing=.018)
    ce=ce.sum()/(subset>=2).sum().clamp_min(1)
    target=ids>0
    edge=((torch.roll(ids,1,1)!=ids)|(torch.roll(ids,1,2)!=ids))&target
    target=torch.stack([target,edge],1).float()
    aux=F.binary_cross_entropy_with_logits(fg,target,weight=1.+4.*target)
    return ce+.42*aux+.003*branch.delta.square().sum(1).mean()
def probes68(dataset,idxs):
    # Valid GT taps form a separate scoring table. No crop or step is supplied to the encoder.
    probes=[]
    for (_,ids,tab),items in zip(dataset,idxs,strict=True):
        pts=[]
        for j in items:
            mk=np.uint8(ids==j)
            x,y,w,h=cv2.boundingRect(mk)
            d=cv2.distanceTransform(np.pad(mk[y:y+h,x:x+w],1),cv2.DIST_L2,5)
            vmax=d.max();ys,xs=np.where(d==vmax)
            loc=np.argmin((xs-xs.mean())**2+(ys-ys.mean())**2)
            pts.append((int(tab[j])-2,int(mk.sum()),x+int(xs[loc])-1,y+int(ys[loc])-1))
        probes.append(pts)
    return probes
@torch.inference_mode()
def assess68(net,b,dev,probes):
    b.eval()
    results={}
    for key in GROUPS:
        data=dev[key];rows=[];correct=[];ss=[]
        for j in range(0,len(data),16):
            group=data[j:j+16];rgb,_,_=array68(group)
            z,_=b.layer(net,rgb)
            points=np.int64([(k,label,area,u,v)for k,pts in enumerate(probes[key][j:j+16]) for label,area,u,v in pts])
            if not len(points):continue
            pos=torch.as_tensor(points,device='cuda')
            v=z[pos[:,0],:,pos[:,4]//4,pos[:,3]//4]
            s=b.classes(v)
            if key=='manual':
                absent=torch.ones(len(codes),dtype=torch.bool,device='cuda')
                absent[[i-2 for i in stock68()]]=False
                s[:,absent]=-100
            pred=s.topk(3,dim=1).indices
            correct.append((pred==pos[:,1:2]).cpu().numpy())
            ss.extend(points[:,2].tolist())
        w=np.vstack(correct);small=np.array(ss)<160
        results[key]=dict(n=len(w),top1=float(w[:,0].mean()),top3=float(w.any(1).mean()),small=float(w[small,0].mean()))
    utility=sum((.37 if k=='manual' else .18)*v['top1']+.09*v['top3'] for k,v in results.items())
    return dict(metrics=results,utility=round(utility,7))
def devset():
    samples={k:load68('dev',k)for k in GROUPS}
    probes={g:probes68(samples[g],rd(B/'dev'/(g+'.json'))['points'])for g in GROUPS}
    return samples,probes
def restore68():
    q=rd(RUN/'winner.json')
    assert config()==q['recipe'] and q['choice']==max(q['history'],key=lambda z:z['dev']['utility'])
    file=RUN/q['choice']['file']
    assert filehash(file)==q['choice']['hash']
    b=Parts68().cuda();b.load_state_dict(load_file(str(file)))
    assert digest28(b)==q['choice']['stamp']
    return b.eval()
def train():
    setup();tic=time.perf_counter()
    if (RUN/'winner.json').is_file():restore68();return
    w=latest28();net=w.net.eval().requires_grad_(False)
    b=Parts68().cuda();b.reduce.load_state_dict(w.branch.input.state_dict());b.up.load_state_dict(w.branch.tokens.state_dict())
    b.pixels.load_state_dict(w.branch.pixels.state_dict())
    before=digest28(b);fixed=digest28(net)
    save(RUN/'start.json',dict(recipe=config(),frozen=fixed,before=before,trainable=sum(p.numel()for p in b.parameters())))
    dev,taps=devset()
    d={k:load68('train',k)for k in GROUPS}
    trainset=d['manual']+d['camera']*2+d['cad']
    epochs=PLAN['epochs'];batch=PLAN['batch']
    total=epochs*math.ceil(len(trainset)/batch)
    print('training',len(trainset),'per epoch',total,'steps. prepared',round(time.perf_counter()-tic),'s',flush=True)
    opt=torch.optim.AdamW(b.parameters(),lr=PLAN['lr'],weight_decay=.014)
    lr=torch.optim.lr_scheduler.OneCycleLR(opt,PLAN['lr'],total_steps=total,pct_start=.11,final_div_factor=20.)
    history=[];updates=0
    for epoch in range(1,epochs+1):
        torch.manual_seed(PLAN['seed']+epoch*525)
        order=np.random.default_rng(PLAN['seed']+epoch*217).permutation(len(trainset))
        count=torch.zeros((),device='cuda');b.train()
        for j in range(0,len(order),batch):
            opt.zero_grad(set_to_none=True)
            items=[trainset[i]for i in order[j:j+batch]]
            loss=loss68(b,net,items)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(b.parameters(),1.,error_if_nonfinite=True)
            opt.step();lr.step();updates+=1;count+=loss.detach()*len(items)
            if j==batch*64 or j==batch*288:print(epoch,j,round(float(count)/(j+len(items)),5),round(time.perf_counter()-tic),'s',flush=True)
        metrics=assess68(net,b,dev,taps)
        stamp=digest28(b)
        assert stamp!=before and fixed==digest28(net)
        path=RUN/f'epoch{epoch}.safetensors';write(path,safebytes(raw28(b)))
        q=dict(epoch=epoch,stamp=stamp,file=path.name,hash=filehash(path),loss=float(count)/len(trainset),dev=metrics,updates=updates)
        save(path.with_suffix('.json'),q);history.append(q)
        print(epoch,'top1',[(k,round(v['top1'],4))for k,v in metrics['metrics'].items()],'utility',metrics['utility'],round(time.perf_counter()-tic),'s',flush=True)
    choice=max(history,key=lambda z:z['dev']['utility'])
    assert updates==total
    save(RUN/'winner.json',dict(recipe=config(),choice=choice,history=history))
    out=assess68(net,restore68(),dev,taps)
    assert out==choice['dev']
    save(RUN/'verified.json',dict(dev=out,unchanged=digest28(net)==fixed))
    print('reloaded',choice['epoch'],out,flush=True)
if __name__=='__main__':train()
