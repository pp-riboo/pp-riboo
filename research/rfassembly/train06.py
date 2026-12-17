"""Localize with direct dense supervision and score the same peaks. Never train on holdouts."""
from match06 import *
from evaluate05 import score
def data(s):
    if s=='test':assert (Z/'locked.json').exists()
    _,rows=cases(s)
    with np.load(Z/f'{s}-match.npz') as a:
        x=gpu(a['x'])
        for r,(_,refs,*_) in zip(a['refs'],rows,strict=True):assert set(r)<=set(refs)
    gt=[]
    for _,_,y,cat,mask in rows:
        t=np.zeros((32,32),np.float32) if y!=1 else cv2.resize(mask.astype('f'),(32,32),interpolation=cv2.INTER_AREA)
        gt.append(t/max(.001,t.max()))
    old=dataset('04',s)
    assert old['y'].tolist()==[r[2] for r in rows]
    m,_,_=project('05')
    with torch.no_grad():
        z,logit=m(old['x'])
        oldmap=F.interpolate(z,32,mode='bilinear',align_corners=False)
        x=torch.cat([x,oldmap],1)
    return x,old['y'],gpu(np.stack(gt)),(logit.argmax(1)==2).cpu().numpy(),old['gt']
class Finder(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('mu',torch.zeros(1,53,1,1))
        self.register_buffer('std',torch.ones_like(self.mu))
        self.net=nn.Sequential(nn.Conv2d(53,48,1),nn.BatchNorm2d(48),nn.SiLU(),
                nn.Conv2d(48,32,3,padding=1),nn.BatchNorm2d(32),nn.SiLU(),nn.Dropout2d(.12),
                nn.Conv2d(32,24,3,padding=1),nn.SiLU(),nn.Conv2d(24,1,1))
    def forward(self,x):
        region=F.max_pool2d(x[:,[0,4,7]].amax(1,keepdim=True),7,1,3)[:,0]>.2
        z=self.net(((x-self.mu)/self.std).clamp(-5,5))[:,0]
        z=z.masked_fill(~region,-18.)
        return z,z.flatten(1).topk(5,dim=1).values.mean(1)
def peaks(z,gt16):
    p=z.flatten(1).argmax(1)
    ix=(p//64)*16+(p%32)//2
    return p.cpu().numpy(),(gt16.flatten(1).gather(1,ix[:,None])[:,0]>0).cpu().numpy()
@torch.no_grad()
def choose(model,d):
    x,y,g,c,t=d
    z,s=model.eval()(x);s=s.sigmoid().cpu().numpy();y=y.cpu().numpy()
    _,hit=peaks(z,t)
    best=None
    for th in np.unique(np.r_[s,1.01])[::-1]:
        m=score(s,c,y,th)
        if m['fp']>1:continue
        loc=int((hit&(y==1)&~c&(s>=th)).sum())
        key=(round((m['tp']+2*loc)/m['missing']-m['cover_alerts']/m['artificial_cover']-m['fp']/m['normal'],7),-m['fp'],loc)
        if best is None or key>best[0]:best=(key,dict(threshold=float(th),localized=loc,metrics=m))
    return best
def main():
    assert not (Z/'locked.json').exists()
    setup()
    x,y,g,_,_=data('train');dv=data('dev')
    model=Finder().cuda()
    model.mu.copy_(x.mean((0,2,3),keepdim=True))
    model.std.copy_(x.std((0,2,3),keepdim=True).clamp_min(.02))
    opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.005)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,plan6['epochs'],eta_min=.00007)
    log=[];best=None;steps=0
    for ep in range(1,plan6['epochs']+1):
        model.train();losses=[]
        for ix in torch.randperm(len(x),device='cuda').split(32):
            a=x[ix];b=g[ix];positive=(y[ix]==1).float()
            if torch.rand(()).item()<.5:a=a.flip(-1);b=b.flip(-1)
            # Shared score forces the strongest region to explain the decision.
            z,s=model(a)
            global_loss=F.binary_cross_entropy_with_logits(s,positive,pos_weight=s.new_tensor(3.))
            flat=b.flatten(1);target=flat/flat.sum(1,keepdim=True).clamp_min(1)
            location=-(target*F.log_softmax(z.flatten(1),dim=1)).sum()/positive.sum().clamp_min(1)
            dense=F.binary_cross_entropy_with_logits(z,b,pos_weight=s.new_tensor(35.))
            loss=global_loss+.47*location+.7*dense
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step();steps+=1;losses.append(loss.item())
        schedule.step()
        key,record=choose(model,dv)
        record.update(epoch=ep,loss=round(float(np.mean(losses)),6),objective=key[0])
        log.append(record)
        if best is None or key>best[0]:
            best=(key,record)
            save_file(model.state_dict(),str(Z/'finder.safetensors'))
        if ep%10==0:print(ep,key,record['loss'],flush=True)
    lock=dict(epochs=log,steps=steps,chosen=best[1],device=x.device.type,params=sum(p.numel() for p in model.parameters()),
            data={p.name:sha(p) for p in [Z/'foreground.safetensors',Z/'finder.safetensors',Z/'foreground.json',Z/'train-match.npz',Z/'dev-match.npz']},
            code={p:sha(A/p) for p in ['foreground06.py','geometry06.py','match06.py','train06.py','protocol06.json']},
            control=sha(W/'locked.json'),parent=plan6['parent'])
    save(Z/'locked.json',lock)
    print('dev',best[1],flush=True)
def locked():
    setup()
    lock=read(Z/'locked.json')
    assert lock['control']==sha(W/'locked.json')
    for k,v in lock['code'].items():assert sha(A/k)==v
    for k,v in lock['data'].items():assert sha(Z/k)==v
    model=Finder()
    model.load_state_dict(load_file(str(Z/'finder.safetensors')))
    return model.cuda().eval(),lock['chosen']['threshold']
if __name__=='__main__':main()
