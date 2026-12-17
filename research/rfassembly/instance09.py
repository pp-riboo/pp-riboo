"""Instance reasoning on known, indexed assemblies only. Compare every projected part independently."""
from surface09 import *
from data09 import names9
def projection9(name):
    name=name.removesuffix('-fixed')
    with np.load(D9/f'{name}-pose.npz') as f:
        import json
        return json.loads(str(f['designs']))
def instances9(mask):
    # Max ID comes from the visible layer. Keep slots even when a part is hidden under another.
    count=int(mask.max())
    ids=torch.arange(1,count+1,device='cuda')
    a=(mask[:,None]==ids[None,:,None,None]).float()
    return F.avg_pool2d(a,2)
def pool_instance(x,owner,heat):
    n,k=owner.shape[:2]
    area=owner.sum((2,3))
    visible=owner*(1-x[:,48:49].clamp(0,1))
    vis=visible.sum((2,3))
    valid=(area>=.75)&(vis>.45)
    z=heat[:,None].float()
    nearby=F.max_pool2d(owner,3,1,1)
    weights=nearby*(1-x[:,48:49])
    ring=(F.max_pool2d(owner,7,1,3)-nearby).clamp_min(0)*x[:,53:54].clamp(0,1)
    def average(w,b):
        a=w.flatten(2)
        return (a@b.flatten(2).transpose(1,2))/a.sum(2,keepdim=True).clamp_min(.01)
    sub=x[:,[0,2,3,8,12,20,21,22,23,24,25,26,27,31,32,33,34,35,41,46,47,54,55,56,59,60,61,62,63]]
    target_stats=average(visible,sub)
    ring_stats=average(ring,sub)
    contrast=target_stats-ring_stats
    # No ID value, color, asset name, kind or designated target in the features.
    values=[vis.log1p(),area.log1p(),vis/area.clamp_min(.05),ring.sum((2,3)).log1p()]
    top=((z+torch.log(nearby.clamp_min(.0001))).flatten(2)).topk(3,dim=2).values
    raw_score=top[:,:,0]
    for channel in (3,20,31,55,56,59,61):
        values.append((weights*x[:,channel:channel+1]).flatten(2).amax(2))
    values.extend([top[:,:,0],top.mean(2),average(visible,z)[:,:,0],average(ring,z)[:,:,0]])
    X=torch.cat([torch.stack(values,2),target_stats,ring_stats,contrast],2)
    return X,valid,raw_score
def grouped_instances(d,heat):
    rows=d['rows'];tx=[];indices=[];valids=[];base=[]
    for file,ids in d['owners'].items():
        sel=select09(rows,file=file)
        assert all(rows[i]['index']==j for j,i in enumerate(sel))
        for offset in range(0,len(ids),32):
            m=sel[offset:offset+32]
            owner=instances9(torch.tensor(ids[offset:offset+32],device='cuda'))
            x,valid,peak=pool_instance(d['x'][m].float(),owner,heat[m])
            tx.append(x);valids.append(valid);base.append(peak);indices.extend(m.tolist())
    assert indices==list(range(len(rows)))
    k=max(t.shape[1] for t in tx)
    pad=lambda a:torch.cat([F.pad(t,(0,0,0,k-t.shape[1]) if t.ndim==3 else (0,k-t.shape[1])) for t in a])
    x=pad(tx);valid=pad(valids);raw=pad(base)
    return dict(x=x,valid=valid,raw=raw,rows=rows)
class Owner9(nn.Module):
    def __init__(self,width=102):
        super().__init__()
        self.register_buffer('mean',torch.zeros(width))
        self.register_buffer('scale',torch.ones(width))
        self.block=nn.Sequential(nn.Linear(width,48),nn.SiLU(),nn.Dropout(.18),nn.Linear(48,16),nn.SiLU(),nn.Linear(16,1))
    def forward(self,x):
        return self.block(((x-self.mean)/self.scale).clamp(-5.,5.))[:,:,0]
def label9(d):
    ix=torch.tensor([r['target'] if r['label']==1 and r['kind']!='hidden' else 0 for r in d['rows']],device='cuda')
    y=(torch.arange(d['x'].shape[1],device='cuda')[None]+1)==ix[:,None]
    return ix,y
def owner_scores(nets,d):
    if not nets:return d['raw'].masked_fill(~d['valid'],-20)
    with torch.no_grad():return torch.stack([net.eval()(d['x']) for net in nets]).mean(0).masked_fill(~d['valid'],-20.)
def owner_network(file):
    sd=load_file(str(D9/file))
    net=Owner9(len(sd['scale'])).cuda()
    net.load_state_dict(sd)
    return net.eval()
def train_owner(d,seed):
    torch.manual_seed(seed)
    x=d['x'];valid=d['valid'];raw=d['raw']
    model=Owner9(x.shape[-1]).cuda()
    mean=x[valid].mean(0);scale=x[valid].std(0)
    model.mean.copy_(mean);model.scale.copy_(scale.clamp_min(.005))
    target,y=label9(d)
    assert torch.all(target[::2]==0)
    rows=torch.arange(1,len(x),2,device='cuda')
    # Supervise visible target instances only during training. No GT filtering in evaluation.
    matched=rows[(target[rows]>0)&(valid[rows]&y[rows]).any(1)]
    neg=rows[target[rows]==0]
    opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.02)
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.003,total_steps=800)
    files=[]
    for step in range(1,801):
        model.train()
        pair=matched[torch.randint(len(matched),(64,),device='cuda')]
        batch=torch.cat([pair,pair-1,neg[torch.randint(len(neg),(20,),device='cuda')]])
        score=model(x[batch]).masked_fill(~valid[batch],-25.)
        good=score[:64].gather(1,target[pair,None]-1)[:,0]
        other=score.masked_fill(y[batch],-25.).amax(1)
        rank=F.softplus(.75+torch.maximum(other[:64],other[64:128])-good)
        loss=F.softplus(-good).mean()+.95*F.softplus(other).mean()+.5*rank.mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step();sch.step()
        if step in (100,250,500,800):
            file=f'instance-{seed}-{step}.safetensors'
            assert not (D9/file).exists()
            save_file(model.state_dict(),str(D9/file));files.append(file)
    return files
def owner_dev(scores,d):
    score,ix=scores.max(1)
    score=score.cpu().numpy();ix=ix.cpu().numpy()+1
    target=np.array([r['target'] for r in d['rows']])
    out={};cuts={}
    for arm in ['pose','fixed']:
        clean=select09(d['rows'],arm=arm,label=0,kind='clear')
        crop=select09(d['rows'],arm=arm,label=0,kind='crop')
        partial=select09(d['rows'],arm=arm,label=0,kind='partial')
        hidden=select09(d['rows'],arm=arm,label=0,kind='hidden')
        # One cut per workflow, calibrated without knowing whether the incoming part is obscured.
        upper=max(np.sort(score[sel])[-1-max(1,int(len(sel)*tol))] for sel,tol in ((clean,.07),(crop,.10),(partial,.10),(hidden,.06)))
        cut=float(upper)+.0001
        cuts[arm]=cut;alert=score>=cut
        for typ in ('clear','crop','partial','hidden'):
            pos=select09(d['rows'],arm=arm,label=1,kind=typ)
            neg=select09(d['rows'],arm=arm,label=0,kind=typ)
            right=ix[pos]==target[pos]
            out[arm+'_'+typ]=dict(tp=int(alert[pos].sum()),fp=int(alert[neg].sum()),id_alert=int((right&alert[pos]).sum()),
                     top_id=int(right.sum()),pairs=len(pos))
    def value(arm):
        v=[]
        for kind in ('clear','crop','partial'):
            q=out[arm+'_'+kind]
            v.append((q['tp']*.28+q['id_alert']*.52+q['top_id']*.20-q['fp']*.45)/q['pairs'])
        return float(np.mean(v))
    return dict(detail=out,utility=.70*value('pose')+.30*value('fixed'),cuts=cuts)
def instdata(split,leader):
    d=visible_data(split,('pose','fixed'))
    nets=[netfocus(leader['kind'],file) for file in leader['files']]
    h=heat9(nets,d['x'])
    return grouped_instances(d,h[:,0])
def instance_fit():
    torch.set_num_threads(2)
    assert not (D9/'sealed.json').exists() and not (D9/'instance-model.json').exists()
    lead=open_ranks()[0]
    d=instdata('train',lead)
    dv=instdata('dev',lead)
    print('instances',len(d['rows']),int(d['valid'].sum()),flush=True)
    packs=[train_owner(d,seed) for seed in (90631,90634,90637)]
    scores=[]
    for step in (-1,0,1,2,3):
        files=[] if step<0 else [row[step] for row in packs]
        nets=[owner_network(f) for f in files]
        result=owner_dev(owner_scores(nets,dv),dv)
        scores.append(dict(**result,files=files))
        print('instance',step,round(result['utility'],4),[result['detail']['pose_'+k]['id_alert'] for k in ('clear','partial','crop')],flush=True)
    save09(D9/'instance-model.json',dict(base=lead,options=scores,chosen=max(scores,key=lambda r:r['utility'])))
if __name__=='__main__':instance_fit()
