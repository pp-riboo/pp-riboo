"""Per-instance mobile inference student. Shared labels, no product or step features.
The runtime judges each photograph independently and abstains on unsupported surfaces."""
from patch85 import *
from mobile84 import F,nn,save,load
from regions83 import get83,targets82
from metric39 import truth39
from collections import defaultdict
S=B/'student'
SPEC85=dict(seed=854388,epochs=9,updates=190,lr=.00155,paired=28,ordinary=62,hard=18,
    objective='Eight-way classification, binary review vs no evidence, frozen v81 probability distillation and within-pair score separation. Hard non-change and coverage negatives. No automatic progression.',
    inputs='One projected slot. 24x24 RGB, CAD expected and behind colors, nominal, behind and target masks. No pose metadata or part ID as learned input.',
    selection='On two disjoint from training OMR dev banks, choose a pooled image-level 3 percent nominal rate threshold and the best mean of missing, change, small and pair-top-1 rates, penalize occlusion and clean false alerts. Raw single image predictions. This establishes only synthetic crop ranking.',
    data='Historical v39 and newly rendered v82 reserve39 product training folds for RGB patch knowledge distillation. Entire product families separated. No labels from test or personal photos.')
class Mobile85(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks=nn.Sequential(unit(12,16),unit(16,24,stride=2),unit(24,24),unit(24,36,stride=2),unit(36,40),unit(40,40),unit(40,28),nn.Conv2d(28,8,1))
    def forward(self,x):
        return self.blocks(x).mean((2,3))
    def layers(self):return list(self.blocks)
def log85(scores):
    return torch.logsumexp(scores[:,1:6],1)-torch.logsumexp(scores[:,[0,6,7]],1)
def training85():
    ref=rd(T/'sealed.json')
    assert ref['plan']==filehash(T/'design.json')
    rows=chunk85([load30(T/(name+'.npz'),h)for name,h in ref['entries'].items()])
    y=rows['y'];links=rows['links']
    assert np.all((y[links[:,1]]>0)&(y[links[:,1]]<6))and np.all((y[links[:,0]]==0)|(y[links[:,0]]>=6))
    k=np.bincount(y)
    p=np.maximum(k[y[links[:,1]]],1)**-.4
    return NS(x=torch.from_numpy(rows['x']).cuda(),y=torch.LongTensor(y).cuda(),soft=torch.tensor(rows['soft'],device='cuda'),
        plain=np.flatnonzero(y==0),other=np.flatnonzero(y>=6),paired=links,weights=p/p.sum())
def batch85(t,rng):
    links=t.paired[rng.choice(len(t.paired),size=SPEC85['paired'],p=t.weights)]
    sel=np.r_[links.T.reshape(-1),rng.choice(t.plain,size=SPEC85['ordinary']),rng.choice(t.other,size=SPEC85['hard'])]
    indices=torch.LongTensor(sel).cuda();x=t.x[indices].float().permute(0,3,1,2)/255
    n=len(x)
    if rng.random()<.5:x=x.flip(2)
    if rng.random()<.5:x=x.flip(3)
    if rng.random()<.4:x=torch.rot90(x,1,(2,3))
    def r(c):return torch.rand(n,c,1,1,device='cuda')
    photo=x[:,:3]
    if rng.random()<.26:
        # Simulate a small residual error in the projection, never alter target geometry.
        photo=torch.roll(photo,[int(rng.integers(-1,2)),int(rng.integers(-1,2))],[2,3])
    if rng.random()<.22:photo=F.avg_pool2d(photo,3,1,1,count_include_pad=False)
    photo=(photo*(.84+.31*r(1))*(.91+.18*r(3))+.075*r(1)-.033).clip(0,1)**(.815+.37*r(1))
    x[:,:3]=(photo+torch.randn_like(photo)*.017).clip(0,1)
    return x.contiguous(memory_format=torch.channels_last),t.y[indices],t.soft[indices]
def make_dev85():
    batches=[];labels=[];offset=0
    for old in (False,True):
        for i in range(len(choices39()['dev'])):
            d=fetch39('dev',i)if old else get83('dev',i)
            truth=truth39('dev',i)if old else targets82('dev',i)
            data=down85(d)
            a=np.argsort(truth['order'])
            for j,k in enumerate(truth['cases']):
                slots=[]
                for ix in a[2*j:2*j+2]:
                    keep=np.flatnonzero((d['index']==ix)&(d['area']>=24))
                    slots.append((offset+keep,d['number'][keep]))
                labels.append((k,slots))
            offset+=len(data);batches.append(data)
    return torch.from_numpy(np.concatenate(batches)).cuda(),labels
@torch.inference_mode()
def predictions85(net,x):
    prob=[]
    for q in x.split(240):
        value=net(q.float().permute(0,3,1,2)/255.)
        prob.append(value.softmax(1))
    return torch.cat(prob).cpu().numpy()
def dev85(net,bank):
    x,labels=bank
    probs=predictions85(net,x)
    score=probs[:,1:6].sum(1)
    verdicts=[]
    def peak(item):
        rows,ids=item
        if not len(rows):return -1.,0
        top=score[rows].argmax()
        return float(score[rows[top]]),int(ids[top])
    for truth,(a,b)in labels:
        clean=peak(a)[0];changed,n=peak(b)
        verdicts.append([truth,clean,changed,n])
    cut=max(.5,sorted(t[1]for t in verdicts)[-max(1,int(.03*len(verdicts)))])
    stats=defaultdict(Counter)
    for k,good,bad,slot in verdicts:
        stats['clean'].update(n=1,fp=int(good>=cut))
        if not k['measurable']:
            stats['covered'].update(n=1,fp=int(bad>=cut))
            continue
        for name in [k['kind'],'visible']+(['small']if k['small']else[]):
            stats[name].update(n=1,hit=int(bad>=cut and slot==k['slot']),paired=int(bad>=cut and slot==k['slot']and good<cut))
    def rate(k,metric='hit'):return stats[k][metric]/max(1,stats[k]['n'])
    score=(.36*rate('missing')+.26*rate('visible')+.24*rate('small')+.14*rate('visible','paired')-rate('covered','fp')*.36-rate('clean','fp'))
    return dict(counts={k:dict(v)for k,v in stats.items()},threshold=cut,metric=round(score,6))
def train85():
    init82();seed25(SPEC85['seed']);assert torch.cuda.is_available()
    data=training85();dev=make_dev85()
    net=Mobile85().cuda().to(memory_format=torch.channels_last)
    print('student',len(data.x),'sites',len(data.paired),'matched',sum(p.numel()for p in net.parameters()),'parameters',flush=True)
    json84(S/'plan.json',dict(training=SPEC85,source=src('student85','patch85','mobile84'),parent=filehash(T/'sealed.json')))
    opt=torch.optim.AdamW(net.parameters(),lr=SPEC85['lr'],weight_decay=.017)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=SPEC85['lr'],total_steps=SPEC85['epochs']*SPEC85['updates'],pct_start=.14)
    rng=np.random.default_rng(SPEC85['seed']);tic=time.time();history=[]
    for epoch in range(1,SPEC85['epochs']+1):
        net.train();values=[]
        for _ in range(SPEC85['updates']):
            x,y,soft=batch85(data,rng)
            out=net(x);logits=log85(out)
            labels=((y>0)&(y<6)).float()
            cross=F.cross_entropy(out,y)
            hard=F.binary_cross_entropy_with_logits(logits,labels)
            teacher=F.binary_cross_entropy_with_logits(logits,soft)
            m=SPEC85['paired'];rank=F.softplus(1.4+logits[:m]-logits[m:2*m]).mean()
            loss=.68*cross+.85*hard+.36*teacher+.20*rank
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.5,error_if_nonfinite=True)
            opt.step();sched.step();values.append(float(loss.detach()))
        net.eval()
        results=dev85(net,dev)
        b=save({k:v.detach().cpu().contiguous()for k,v in net.state_dict().items()})
        new84(S/('net-%02d.safetensors'%epoch),b)
        row=dict(epoch=epoch,digest=sha(b),loss=round(float(np.mean(values)),5),**results)
        history.append(row)
        print('epoch',epoch,row['metric'],round(row['threshold'],4),row['counts']['visible'],row['counts']['missing'],int(time.time()-tic),'s',flush=True)
    best=max(history,key=lambda a:a['metric'])
    json84(S/'choice.json',dict(design=filehash(S/'plan.json'),history=history,choice=best))
    export84(chosen85(),M/'android/Check85.bytes',b'RBC5')
def chosen85():
    best=rd(S/'choice.json')['choice']
    b=(S/('net-%02d.safetensors'%best['epoch'])).read_bytes();assert sha(b)==best['digest']
    net=Mobile85();net.load_state_dict(load(b));return net.eval()
if __name__=='__main__':train85()
