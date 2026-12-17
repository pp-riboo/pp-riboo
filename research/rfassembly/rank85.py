"""A small, transferable reliability head for the mobile model.
Does the visible difference favor the newly revealed surface vs nominal color?
No stage numbers, image identifiers or part classes are inputs."""
from refit85 import *
from mobile84 import torch,nn
from patch85 import TYPES
import struct
R=P/'v85/reliability'
RULE=dict(seed=856214,epochs=8,iterations=108,lr=.0015,
  inputs='Eight compact verifier probabilities, visible vs underlay color margins, proximity of competing sites, camera residual, relative scale. No frame, stage or slot identity features.',
  learning='Matched controls. Binary aligned error versus normal or displaced projection. Only geometric target IoU >=0.50 counts, occluded and wrong sites are negatives. 31146 training photos remain in memory. Use weak positives only for an unambiguous one-site real annotation.',
  guard='Baseline and reliability share original threshold selection budget, never increase development actual normal or wrong review. Require strict omission gain with no loss of correct real or total structural positions, no added normal false reviews. One common threshold, no automatic progression.')
def combine85(prob,aux,pose,allowed):
    assert prob.shape[1]==8 and aux.shape[1]==20
    p=prob[:,1:6].sum(1)
    n=len(p);visible=np.where(allowed,p,0.)
    best=visible.max(initial=0.)
    cols=aux[:,4:]
    outside=np.maximum(0,visible.sum()-p)/max(1,int(allowed.sum())-1)
    fields=np.column_stack([prob,cols,
        np.minimum(1.,np.sqrt(aux[:,0])/48.),np.minimum(1.,aux[:,3]/250.),
        p,p-best,outside,aux[:,6]-aux[:,8],aux[:,6]-aux[:,16],
        np.full(n,pose[13]),np.full(n,pose[15]),np.full(n,min(1.,max(0.,pose[17]*12))),
        p*(aux[:,6]-aux[:,8]),p*aux[:,5]])
    assert fields.shape==(n,36)
    return np.float32(fields)
def frames85(z):
    for key,q,k in candidates85(z):
        t=int(q['target'])
        for side in (0,1):
            target=(np.arange(len(q['skip']))==t)&(q['iou'][side]>=.5)
            yield NS(x=q['x'][side],aux=q['aux'][side],p=q['p'][side],skip=q['skip'],real=False,role=k if side else 0,
                     small=bool(q['area']<350),on=target,solo=True)
    for case in actual85(z):
        q=case.obs
        yield NS(x=q['x'],aux=q['aux'],p=q['p'],skip=q['skip'],real=True,role=0 if case.proper else 2,
            small=False,on=case.group&(case.region>.1),solo=bool(case.group.sum()==1))
def table85(z,model):
    tables=list(frames85(z))
    pixels=torch.from_numpy(np.concatenate([s.x for s in tables])).cuda()
    pc=predictions85(model,pixels)
    i=0
    for s in tables:
        n=len(s.x);s.prob=pc[i:i+n];i+=n
        s.ok=supported85(s.x,s.aux,s.skip,s.p)&(s.prob[:,6:8].sum(1)<.4)
        s.mat=combine85(s.prob,s.aux,s.p,s.ok)
        del s.x
    return tables
def positives(tables):
    data=[];y=[];w=[]
    for row in tables:
        for i in np.flatnonzero(row.ok):
            pos=bool(1<=row.role<=5 and row.on[i])
            if row.real and row.role and (not row.solo or not pos):continue
            data.append(row.mat[i])
            y.append(int(pos))
            weight=(1.3 if row.role==1 else 1.)if pos else(1.7 if row.role in (0,6)else 1.)
            w.append(weight*(6.0 if row.real else 1.))
    arr=np.float64(w);labels=np.array(y)
    for j in (0,1):
        where=labels==j;arr[where]/=arr[where].sum()*2
    return torch.as_tensor(np.stack(data),device='cuda'),torch.tensor(y,dtype=torch.float32,device='cuda'),arr
def model85():
    return nn.Sequential(nn.Linear(36,24),nn.ReLU(),nn.Linear(24,12),nn.ReLU(),nn.Linear(12,1))
@torch.no_grad()
def cards85(net,tables):
    x=np.concatenate([s.mat for s in tables]);p=net(torch.tensor(x,device='cuda')).squeeze(1).sigmoid().cpu().numpy()
    rows=[];i=0
    for s in tables:
        pred=p[i:i+len(s.mat)];i+=len(s.mat)
        scores=np.where(s.ok,pred,-1.)
        k=scores.argmax()
        rows.append(dict(real=s.real,role=s.role,small=s.small,value=float(scores[k]),right=bool(s.on[k]and s.ok[k]),
                     typed=int(1+np.argmax(s.prob[k,1:6])),has=bool(s.ok.any()),all=bool(s.ok.all())))
    return rows
def legal85(row,base):
    b=base['stats'];a=row['stats']
    return bool(row['allowed']and a['missing']['hit']>b['missing']['hit']and a['structure']['hit']>=b['structure']['hit']
       and a['real_error']['hit']>=b['real_error']['hit']and a['normal']['fp']<=b['normal']['fp']
       and a['covered']['fp']<=b['covered']['fp']and a['missing']['wrong']<=b['missing']['wrong']and row['merit']>base['merit'])
def assemble85():
    init82();seed25(RULE['seed']);rng=np.random.default_rng(RULE['seed'])
    model=mobile85().cuda()
    train=table85('train',model);dev=table85('dev',model)
    x,y,w=positives(train)
    print('reliability train',len(x),int(y.sum()),'held dev',len(dev),flush=True)
    original=rd(S85/'selection.json')['chosen']
    json84(R/'plan.json',dict(method=RULE,parent=filehash(S85/'selection.json'),code=src('rank85','refit85','phone85'),observed=len(x)))
    net=model85().cuda()
    opts=torch.optim.AdamW(net.parameters(),lr=RULE['lr'],weight_decay=.028)
    sched=torch.optim.lr_scheduler.OneCycleLR(opts,max_lr=RULE['lr'],total_steps=RULE['epochs']*RULE['iterations'],pct_start=.18)
    history=[];states=[]
    for epoch in range(1,RULE['epochs']+1):
        net.train()
        for _ in range(RULE['iterations']):
            ix=torch.LongTensor(rng.choice(len(y),size=240,p=w)).cuda();t=x[ix]
            logits=net(t+torch.randn_like(t)*.015).squeeze(1)
            cost=loss.binary_cross_entropy_with_logits(logits,y[ix])
            opts.zero_grad(set_to_none=True);cost.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.2,error_if_nonfinite=True)
            opts.step();sched.step()
        net.eval()
        rows=cards85(net,dev);card=calibrated85(rows)
        card['epoch']=epoch;card['use']=legal85(card,original)
        raw=b'RBR5'+b''.join(q.detach().cpu().numpy().astype('<f4').tobytes()for q in net.parameters())
        card['digest']=sha(raw);states.append(raw);history.append(card)
        d=card['stats']
        print(epoch,card['use'],card['merit'],card['cut'],d['missing'],d['normal']['fp'],d['structure']['hit'],d['real_error']['hit'],flush=True)
    candidates=[c for c in history if c['use']]
    policy=max(candidates,key=lambda q:q['merit'])if candidates else original
    apply=bool(candidates)
    json84(R/'policy.json',dict(plan=filehash(R/'plan.json'),initial=original,history=history,selected=policy,recalibrate=apply))
    if apply:new84(M/'android/Rank85.bytes',states[policy['epoch']-1])
    print('rank lock',apply,'cut',policy['cut'],flush=True)
if __name__=='__main__':assemble85()
